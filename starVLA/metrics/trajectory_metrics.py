# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Trajectory Metrics: DTW, NDTW, ATE, FDE

"""
轨迹评估指标 — DTW, NDTW, ATE, FDE

Trajectory evaluation metrics for UAV path prediction.

指标概览 / Metrics Overview:
    - DTW (Dynamic Time Warping): 动态时间规整距离, 衡量两条轨迹的形状相似度
      允许时间轴上的非线性对齐, 越小越好
    - NDTW (Normalized DTW): 归一化 DTW, 映射到 [0, 1] 区间
      NDTW = exp(-DTW / (threshold * path_length)), 越高越好 (1.0 = 完美匹配)
    - ATE (Absolute Trajectory Error): 绝对轨迹误差
      ATE = mean(||p_pred - p_gt||_2), 逐时间步欧氏距离的均值
    - FDE (Final Displacement Error): 终点位移误差
      FDE = ||p_pred[-1] - p_gt[-1]||_2, 仅考虑轨迹终点的误差

张量形状约定 / Tensor Shape Convention:
    单条轨迹: [T, D] — T 为时间步数, D 为特征维度 (如 PWVA 模式下 D=12)
    批量轨迹: [B, H, D] — B 为 batch size, H 为预测 horizon, D 为特征维度
"""

import numpy as np
import torch
from typing import Optional, Tuple, Union
from scipy.spatial.distance import cdist


def dtw_distance(
    seq1: np.ndarray,
    seq2: np.ndarray,
    dist_func: str = "euclidean"
) -> Tuple[float, np.ndarray]:
    """
    计算两条序列之间的动态时间规整 (DTW) 距离。

    Compute Dynamic Time Warping distance between two sequences.

    算法步骤 / Algorithm Steps:
        1. 构建成对距离矩阵 cost: [T1, T2] — 两条轨迹所有点对之间的欧氏距离
        2. 初始化 DTW 累计代价矩阵: [T1+1, T2+1], 边界填充 inf, dtw[0,0]=0
        3. 动态规划填充: dtw[i,j] = cost[i-1,j-1] + min(dtw[i-1,j], dtw[i,j-1], dtw[i-1,j-1])
           - dtw[i-1, j]:   插入操作 (seq1 的第 i 个点对齐 seq2 的空隙)
           - dtw[i, j-1]:   删除操作 (seq2 的第 j 个点对齐 seq1 的空隙)
           - dtw[i-1, j-1]: 匹配操作 (seq1[i] 对齐 seq2[j])
        4. 最终 DTW 距离 = dtw[T1, T2]

    Args:
        seq1: 第一条轨迹 [T1, D] — T1 个时间步, 每步 D 维特征
        seq2: 第二条轨迹 [T2, D] — T2 个时间步, 每步 D 维特征
        dist_func: 距离函数 ('euclidean', 'cityblock' 等)

    Returns:
        (DTW 距离, DTW 累计代价矩阵 [T1+1, T2+1])
    """
    n, m = len(seq1), len(seq2)

    # 计算成对距离矩阵: cost[i, j] = ||seq1[i] - seq2[j]||  形状 [T1, T2]
    cost = cdist(seq1, seq2, metric=dist_func)

    # 初始化 DTW 动态规划矩阵: [T1+1, T2+1], 边界为 inf
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0  # 起始点代价为 0

    # 填充 DTW 矩阵 — 逐行逐列动态规划
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dtw[i, j] = cost[i-1, j-1] + min(
                dtw[i-1, j],    # 插入: seq1 前进, seq2 不动
                dtw[i, j-1],    # 删除: seq1 不动, seq2 前进
                dtw[i-1, j-1]   # 匹配: 两条轨迹同时前进
            )

    return dtw[n, m], dtw


def ndtw(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 3.0,
) -> float:
    """
    计算归一化 DTW (NDTW) 分数。

    Compute Normalized DTW (NDTW) score.

    公式 / Formula:
        NDTW = exp(-DTW / (threshold * path_length))
        其中 path_length = len(pred) + len(target)

    NDTW 将 DTW 距离归一化到 [0, 1] 区间:
        - 1.0 表示完美匹配 (DTW = 0)
        - 趋近于 0 表示轨迹差异极大
    threshold 控制归一化的灵敏度, 越大容忍度越高。

    Args:
        pred: 预测轨迹 [T, D]
        target: 真值轨迹 [T, D]
        threshold: 归一化阈值, 控制对 DTW 距离的灵敏度

    Returns:
        NDTW 分数, 范围 [0, 1], 越高越好
    """
    # 先计算原始 DTW 距离
    dtw_dist, _ = dtw_distance(pred, target)
    # 路径总长度 = 两条轨迹的时间步数之和
    path_length = len(pred) + len(target)

    # 归一化: 通过指数函数将 DTW 映射到 [0, 1]
    ndtw_score = np.exp(-dtw_dist / (threshold * path_length))

    return float(ndtw_score)


def ate(
    pred: np.ndarray,
    target: np.ndarray,
    position_only: bool = True,
    position_indices: Tuple[int, int] = (0, 3),
) -> float:
    """
    计算绝对轨迹误差 (ATE)。

    Compute Absolute Trajectory Error (ATE).

    公式 / Formula:
        ATE = mean(||p_pred[t] - p_gt[t]||_2),  t = 0, 1, ..., T-1
        即逐时间步计算预测位置与真值位置的欧氏距离, 然后取均值。

    Args:
        pred: 预测轨迹 [T, D]
        target: 真值轨迹 [T, D]
        position_only: 若为 True, 仅使用位置分量 (前3维: x, y, z)
        position_indices: 位置分量的索引范围 (start, end), 默认 (0, 3) 即 x/y/z

    Returns:
        ATE 值 (越小越好), 单位与位置坐标一致
    """
    if position_only:
        # 仅提取位置分量 [T, 3], 忽略速度和加速度
        start, end = position_indices
        pred = pred[:, start:end]
        target = target[:, start:end]

    # 逐时间步计算欧氏距离: ||p_pred[t] - p_gt[t]||_2, 形状 [T]
    errors = np.sqrt(np.sum((pred - target) ** 2, axis=-1))

    # 返回所有时间步误差的均值
    return float(np.mean(errors))


def fde(
    pred: np.ndarray,
    target: np.ndarray,
    position_indices: Tuple[int, int] = (0, 3),
) -> float:
    """
    计算终点位移误差 (FDE)。

    Compute Final Displacement Error (FDE).

    公式 / Formula:
        FDE = ||p_pred[-1] - p_gt[-1]||_2
        即仅考虑轨迹最后一个时间步 (终点) 的位置误差。
        FDE 衡量模型对长期目标位置的预测精度。

    Args:
        pred: 预测轨迹 [T, D]
        target: 真值轨迹 [T, D]
        position_indices: 位置分量的索引范围 (start, end), 默认 (0, 3) 即 x/y/z

    Returns:
        FDE 值 (越小越好), 单位与位置坐标一致
    """
    start, end = position_indices

    # 提取轨迹终点的位置分量: [D_pos] (如 [3] 对应 x/y/z)
    pred_end = pred[-1, start:end]       # 预测轨迹终点位置
    target_end = target[-1, start:end]   # 真值轨迹终点位置

    # 计算终点之间的欧氏距离
    return float(np.sqrt(np.sum((pred_end - target_end) ** 2)))


class TrajectoryMetrics:
    """
    批量轨迹指标计算器。

    Batch trajectory metrics computation.

    对一个 batch 的预测和真值轨迹计算 DTW, NDTW, ATE, FDE 四项指标,
    逐样本计算后返回均值和标准差。

    输入形状: pred/target [B, H, D] 或 [H, D] (单条轨迹)
    输出: {dtw_mean, dtw_std, ndtw_mean, ndtw_std, ate_mean, ate_std, fde_mean, fde_std}
    """

    def __init__(
        self,
        output_mode: str = "PWVA",
        ndtw_threshold: float = 3.0,
    ):
        """
        初始化轨迹指标计算器。

        Initialize TrajectoryMetrics.

        Args:
            output_mode: 输出模式, 用于确定位置分量索引
                         PW/PWVA 模式下位置为前 3 维 (x, y, z)
            ndtw_threshold: NDTW 归一化阈值, 控制对 DTW 距离的灵敏度
        """
        self.output_mode = output_mode
        self.ndtw_threshold = ndtw_threshold

        # PW/PWVA: position is always at indices 0:3
        if output_mode in ["PW", "PWVA"]:
            self.position_indices = (0, 3)
        else:
            self.position_indices = (0, 3)  # fallback

    def compute(
        self,
        pred: Union[np.ndarray, torch.Tensor],
        target: Union[np.ndarray, torch.Tensor],
        return_per_sample: bool = False,
    ) -> dict:
        """
        计算所有轨迹评估指标。

        Compute all trajectory metrics.

        计算流程 / Computation Flow:
            1. 输入: pred/target [B, H, D] — B 个样本, H 步预测, D 维特征
            2. 逐样本 (i = 0..B-1) 计算:
               - 提取位置分量 p_pos [H, 3], t_pos [H, 3]
               - DTW: dtw_distance(p_pos, t_pos) → 标量距离
               - NDTW: ndtw(p_pos, t_pos) → [0, 1] 分数
               - ATE: ate(p, t) → 平均轨迹误差
               - FDE: fde(p, t) → 终点位移误差
            3. 聚合: 对 B 个样本的每项指标取均值和标准差

        Args:
            pred: 预测轨迹 [B, H, D] 或 [H, D] (单条轨迹)
            target: 真值轨迹 [B, H, D] 或 [H, D]

        Returns:
            指标字典: {dtw_mean, dtw_std, ndtw_mean, ndtw_std,
                       ate_mean, ate_std, fde_mean, fde_std}
        """
        # 若输入为 PyTorch Tensor, 转换为 NumPy 数组
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()

        # 处理单条轨迹: [H, D] → [1, H, D]
        if pred.ndim == 2:
            pred = pred[np.newaxis, ...]
            target = target[np.newaxis, ...]

        B = pred.shape[0]  # batch 中的样本数
        metrics = {
            "dtw": [],    # 每个样本的 DTW 距离
            "ndtw": [],   # 每个样本的 NDTW 分数
            "ate": [],    # 每个样本的 ATE
            "fde": [],    # 每个样本的 FDE
        }

        # 逐样本计算指标
        for i in range(B):
            p, t = pred[i], target[i]  # 单条轨迹: [H, D]

            # 提取位置分量用于 DTW 计算 (仅用 x, y, z)
            if self.position_indices:
                start, end = self.position_indices
                p_pos = p[:, start:end]   # [H, 3] — 预测位置
                t_pos = t[:, start:end]   # [H, 3] — 真值位置
            else:
                p_pos, t_pos = p, t

            # DTW: 动态时间规整距离 (基于位置)
            dtw_dist, _ = dtw_distance(p_pos, t_pos)
            metrics["dtw"].append(dtw_dist)

            # NDTW: 归一化 DTW 分数 ∈ [0, 1]
            ndtw_score = ndtw(p_pos, t_pos, self.ndtw_threshold)
            metrics["ndtw"].append(ndtw_score)

            # ATE: 绝对轨迹误差 = mean(||p_pred - p_gt||_2)
            ate_val = ate(p, t, position_only=True, position_indices=self.position_indices or (0, 3))
            metrics["ate"].append(ate_val)

            # FDE: 终点位移误差 = ||p_pred[-1] - p_gt[-1]||_2
            fde_val = fde(p, t, position_indices=self.position_indices or (0, 3))
            metrics["fde"].append(fde_val)

        # 聚合: 对所有样本取均值和标准差
        result = {
            "dtw_mean": float(np.mean(metrics["dtw"])),
            "dtw_std": float(np.std(metrics["dtw"])),
            "ndtw_mean": float(np.mean(metrics["ndtw"])),
            "ndtw_std": float(np.std(metrics["ndtw"])),
            "ate_mean": float(np.mean(metrics["ate"])),
            "ate_std": float(np.std(metrics["ate"])),
            "fde_mean": float(np.mean(metrics["fde"])),
            "fde_std": float(np.std(metrics["fde"])),
        }

        # 可选: 返回每个样本的指标列表 (用于 bad case 分析)
        if return_per_sample:
            result["per_sample_dtw"] = metrics["dtw"]
            result["per_sample_ndtw"] = metrics["ndtw"]
            result["per_sample_ate"] = metrics["ate"]
            result["per_sample_fde"] = metrics["fde"]

        return result


# Convenience function
def compute_trajectory_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    output_mode: str = "PWVA",
) -> dict:
    """
    Compute trajectory metrics for a batch.

    Args:
        pred: Predictions [B, H, D]
        target: Ground truth [B, H, D]
        output_mode: Output mode

    Returns:
        Dictionary with metric values
    """
    metrics = TrajectoryMetrics(output_mode=output_mode)
    return metrics.compute(pred, target)
