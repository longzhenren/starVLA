"""
ActionChunkEnsembler — 多步预测的时序加权集成
================================================

模型每步输出 H 个未来动作 (action chunk)，多步之间存在重叠区域。
本模块通过对重叠预测加权平均，提升轨迹平滑性和预测稳定性。

示意图 (H=4):
  step 0:  [a0, a1, a2, a3]
  step 1:       [b0, b1, b2, b3]
  step 2:            [c0, c1, c2, c3]
                      ↑
  执行 step 2 的动作 = weighted_avg(a2, b1, c0)

权重模式:
  - first:              不集成，直接取最新 chunk 的第 0 步（等效旧行为）
  - uniform:            所有覆盖该步的预测等权平均
  - linear_decay:       距当前步越远的预测权重线性衰减  w = 1 - offset/H
  - exponential_decay:  w = exp(-decay_rate * offset)
"""

import numpy as np
from collections import deque
from typing import Optional


class ActionChunkEnsembler:
    """Weighted temporal integration of overlapping action chunks."""

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        weight_mode: str = "linear_decay",
        decay_rate: float = 0.3,
    ):
        self.horizon = horizon
        self.action_dim = action_dim
        self.weight_mode = weight_mode
        self.decay_rate = decay_rate

        # buffer: list of (global_step_when_predicted, actions[H, D])
        self.chunk_buffer: deque = deque(maxlen=horizon)
        self.current_step: int = 0

    # ------------------------------------------------------------------
    def reset(self):
        self.chunk_buffer.clear()
        self.current_step = 0

    # ------------------------------------------------------------------
    def add_chunk(self, actions: np.ndarray):
        """Register a new H-step prediction made at ``current_step``.

        Args:
            actions: [H, D] normalised actions predicted at this step.
        """
        self.chunk_buffer.append((self.current_step, actions.copy()))

    # ------------------------------------------------------------------
    def get_action(self) -> np.ndarray:
        """Return the ensembled action for the **next** step to execute.

        If weight_mode == 'first', returns the 0-th action of the latest chunk
        (equivalent to taking just the first predicted action, the old behavior).

        Returns:
            action: [D] normalised action vector.
        """
        if not self.chunk_buffer:
            return np.zeros(self.action_dim, dtype=np.float32)

        if self.weight_mode == "first":
            _, latest_chunk = self.chunk_buffer[-1]
            return latest_chunk[0].copy()

        target_step = self.current_step + 1
        weighted_sum = np.zeros(self.action_dim, dtype=np.float64)
        weight_sum = 0.0

        for pred_step, chunk in self.chunk_buffer:
            # offset: index within this chunk that covers target_step
            offset = target_step - pred_step - 1
            if offset < 0 or offset >= chunk.shape[0]:
                continue
            w = self._weight(offset)
            weighted_sum += chunk[offset].astype(np.float64) * w
            weight_sum += w

        if weight_sum > 0:
            return (weighted_sum / weight_sum).astype(np.float32)

        # fallback: latest chunk, first action
        _, latest_chunk = self.chunk_buffer[-1]
        return latest_chunk[0].astype(np.float32).copy()

    # ------------------------------------------------------------------
    def step(self):
        """Advance the global clock by one and prune expired chunks."""
        self.current_step += 1
        while self.chunk_buffer:
            pred_step, chunk = self.chunk_buffer[0]
            if pred_step + chunk.shape[0] <= self.current_step:
                self.chunk_buffer.popleft()
            else:
                break

    # ------------------------------------------------------------------
    def _weight(self, offset: int) -> float:
        """Compute weight for a prediction at *offset* position in its chunk.

        ``offset=0`` means this was predicted as the immediate next action
        (highest confidence); larger offset means the prediction was made
        further in the past for a further-out future step.
        """
        if self.weight_mode == "uniform":
            return 1.0
        elif self.weight_mode == "linear_decay":
            return max(0.0, 1.0 - offset / self.horizon)
        elif self.weight_mode == "exponential_decay":
            return float(np.exp(-self.decay_rate * offset))
        return 1.0  # fallback
