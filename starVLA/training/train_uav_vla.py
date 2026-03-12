# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# UAV-VLA Trainer with LoRA support and modular loss/metrics

"""
UAV-VLA 训练器 — 支持 LoRA/SFT 的无人机轨迹预测训练

UAV-VLA Trainer: Specialized trainer for UAV trajectory prediction.

整体流程 / Overall Pipeline:
    config (YAML) → build_model (Qwen+FlowMatching/OFT)
                   → prepare_data (UAV CSV/HF dataset → DataLoader)
                   → setup_optimizer (AdamW + cosine scheduler)
                   → UAVVLATrainer.train() 训练循环

数据流 / Data Flow:
    batch: List[Dict]
      ├─ image:  List[PIL.Image]      — 无人机摄像头图像
      ├─ lang:   str                  — 自然语言指令 (如 "飞到前方的树")
      ├─ state:  np.ndarray [1, D]    — 当前观测状态 (位置/速度/加速度)
      └─ action: np.ndarray [H, D]    — 未来 H 步观测轨迹 (ground truth)

    model.forward(batch)
      → FlowMatching 模式: 返回 {action_loss: scalar}
      → 直接回归模式:    返回 {pred_actions: [B, H, D]}

Features:
- LoRA (default) and SFT training modes
  LoRA (默认) 和 SFT 全参数微调两种训练模式
- Modular LossManager with physics-consistent losses
  模块化损失管理器, 支持物理一致性损失
- Trajectory metrics (DTW, NDTW, ATE, FDE)
  轨迹评估指标: 动态时间规整、归一化DTW、绝对轨迹误差、终点位移误差
- Best checkpoint based on NDTW
  基于 NDTW 指标自动保存最优检查点
- WandB integration
  支持 Weights & Biases 实验追踪
"""

import argparse
import gc
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import get_scheduler

# Local imports
from starVLA.model.framework import build_framework
from starVLA.training.trainer_utils.trainer_tools import (
    TrainerUtils,
    build_param_lr_groups,
    normalize_dotlist_args,
)
from starVLA.training.trainer_utils.config_tracker import wrap_config, AccessTrackedConfig
from starVLA.training.lora_utils import (
    LoRATrainingConfig,
    apply_lora_to_model,
    create_lora_config_from_dict,
    print_trainable_parameters,
    save_lora_weights,
    TrainingMode,
    PEFT_AVAILABLE,
)
from starVLA.losses import create_loss_manager, LossConfig
from starVLA.metrics import TrajectoryMetrics, compute_trajectory_metrics
from starVLA.dataloader.uav import (
    UAVTrajectoryDataset,
    UAVDatasetConfig,
    build_uav_dataloader,
    get_uav_dataset,
)
from starVLA.training.depth_expert_integration import (
    create_depth_expert_wrapper,
    create_depth_loss_manager,
)

# HuggingFace dataset support
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "hf_uav_dataset",
        os.path.join(os.path.dirname(__file__), "../dataloader/hf_uav_dataset.py")
    )
    hf_uav_dataset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hf_uav_dataset)
    HF_DATASET_AVAILABLE = True
except Exception as e:
    logger.warning(f"HuggingFace dataset not available: {e}")
    HF_DATASET_AVAILABLE = False

logger = get_logger(__name__)

# Initialize accelerator (DeepSpeed temporarily disabled due to compatibility issues with LoRA)
# TODO: Re-enable DeepSpeed after resolving parameter group issues
accelerator = Accelerator()
logger.info("Using default Accelerator (DeepSpeed disabled)")

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class UAVVLATrainer(TrainerUtils):
    """
    UAV-VLA Trainer with LoRA support and modular loss/metrics.

    Supports:
    - LoRA (default) and SFT training modes
    - Modular LossManager with configurable losses
    - Trajectory metrics (DTW, NDTW, ATE, FDE)
    - Best checkpoint selection based on primary metric
    """

    def __init__(
        self,
        cfg,
        model: torch.nn.Module,
        train_dataloader,
        val_dataloader,
        optimizer,
        lr_scheduler,
        accelerator: Accelerator,
    ):
        """
        初始化 UAV-VLA 训练器。

        Args:
            cfg: OmegaConf 配置对象, 包含训练超参数、数据集设置、损失权重等
            model: VLA 模型 (如 Qwen_GR00T), 包含 VLM 编码器 + 动作头
            train_dataloader: 训练数据加载器, 每个 batch 为 List[Dict]
            val_dataloader: 验证数据加载器, 用于评估轨迹预测质量
            optimizer: AdamW 优化器, 对不同模块使用不同学习率
            lr_scheduler: 学习率调度器 (cosine with warmup)
            accelerator: HuggingFace Accelerator, 管理分布式训练和混合精度
        """
        self.config = cfg                          # 全局配置 (OmegaConf)
        self.model = model                         # VLA 模型 (VLM + ActionHead)
        self.train_dataloader = train_dataloader   # 训练数据迭代器
        self.val_dataloader = val_dataloader       # 验证数据迭代器
        self.optimizer = optimizer                 # AdamW 优化器
        self.lr_scheduler = lr_scheduler           # 学习率调度器
        self.accelerator = accelerator             # 分布式训练加速器

        # 训练状态 / Training state
        self.completed_steps = 0    # 已完成的训练步数
        self.best_metric = None     # 最优指标值 (如 NDTW)
        self.best_step = 0          # 最优指标对应的训练步数
        self.non_finite_skip_streak = 0  # 连续非有限值跳步计数
        self.max_non_finite_skip_streak = int(
            self.config.trainer.get("max_non_finite_skip_streak", 50)
        )

        # 初始化损失管理器 — 包含 Huber/RMSE/Endpoint/Smoothness/Physics/Directional 等损失
        self._init_loss_manager()

        # 初始化轨迹评估指标 — DTW, NDTW, ATE, FDE
        self._init_metrics()

        # 初始化Depth-Expert (如果启用)
        self._init_depth_expert()

        # 计算全局 batch size = per_device_bs * num_gpus * grad_accum_steps
        self.total_batch_size = self._calculate_total_batch_size()

    def _init_loss_manager(self):
        """初始化模块化损失管理器 — 支持 Huber/RMSE/Endpoint/Smoothness/Physics/Directional 等损失。"""
        loss_cfg = self.config.get("loss", {})

        self.loss_manager = create_loss_manager(
            output_mode=loss_cfg.get("output_mode", "PWVA"),
            dt=loss_cfg.get("dt", 0.2),
            loss_config=dict(loss_cfg),
        )

        logger.info(f"Initialized LossManager: {self.loss_manager}")
        logger.info(
            "Loss switches | base=%s rmse=%s endpoint=%s smoothness=%s jerk=%s physics=%s directional=%s",
            loss_cfg.get("enable_base", True),
            loss_cfg.get("enable_rmse", False),
            loss_cfg.get("enable_endpoint", True),
            loss_cfg.get("enable_smoothness", True),
            loss_cfg.get("enable_jerk", False),
            loss_cfg.get("enable_physics", True),
            loss_cfg.get("enable_directional", True),
        )

    def _init_metrics(self):
        """初始化轨迹评估指标 — DTW, NDTW, ATE, FDE 用于验证集评估。"""
        metrics_cfg = self.config.get("metrics", {})

        self.trajectory_metrics = TrajectoryMetrics(
            output_mode=self.config.datasets.vla_data.get("output_mode", "PWVA"),
            ndtw_threshold=metrics_cfg.get("ndtw_threshold", 3.0),
        )

        # 最优检查点的主指标 — 默认为 ndtw_mean (越高越好)
        self.primary_metric = metrics_cfg.get("primary_metric", "ndtw_mean")
        self.primary_metric_mode = metrics_cfg.get("primary_metric_mode", "max")

        logger.info(f"Primary metric: {self.primary_metric} (mode: {self.primary_metric_mode})")

    def _init_depth_expert(self):
        """初始化Depth-Expert模块（如果启用）"""
        self.depth_expert_wrapper = create_depth_expert_wrapper(
            self.config,
            device=self.accelerator.device,
        )
        self.depth_loss_manager = create_depth_loss_manager(self.config)

        if self.depth_expert_wrapper is not None:
            logger.info("Depth-Expert enabled")
            logger.info(f"  - use_time_conditioning: {self.depth_expert_wrapper.use_time_conditioning}")
            logger.info(f"  - num_depth_tokens: {self.depth_expert_wrapper.depth_expert.num_depth_tokens}")
        else:
            logger.info("Depth-Expert disabled")

    def _calculate_total_batch_size(self) -> int:
        """计算全局有效 batch size = 单卡bs * GPU数 * 梯度累积步数。"""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.config.trainer.gradient_accumulation_steps
        )

    def prepare_training(self):
        """Prepare for training."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.get("seed", 42) + rank
        set_seed(seed)

        # Initialize checkpointing
        self._init_checkpointing()

        # Apply LoRA if enabled
        self._apply_training_mode()

        # Freeze specified modules
        self._apply_freeze_modules()

        # Print trainable parameters
        print_trainable_parameters(self.model)

        # Check if using HF dataset (contains PIL Images that can't be auto-batched)
        dataset_py = self.config.datasets.vla_data.get("dataset_py", "uav_datasets")
        use_hf_dataset = dataset_py == "hf_uav_datasets" or self.config.datasets.vla_data.get("streaming", False)

        # Setup distributed training
        if use_hf_dataset:
            # Don't prepare dataloader for HF datasets (PIL Images can't be auto-batched by accelerate)
            self.model, self.optimizer, _ = self.setup_distributed_training(
                self.accelerator,
                self.model,
                self.optimizer,
                None,
            )
            logger.info("Skipping dataloader preparation for HuggingFace dataset (contains PIL Images)")
        else:
            self.model, self.optimizer, self.train_dataloader = self.setup_distributed_training(
                self.accelerator,
                self.model,
                self.optimizer,
                self.train_dataloader,
            )

        if self.val_dataloader is not None and not use_hf_dataset:
            self.val_dataloader = self.accelerator.prepare(self.val_dataloader)

        # Initialize WandB only if it's in trackers
        self._wandb_enabled = False
        if "wandb" in self.config.get("trackers", []):
            self._init_wandb()

    def _apply_training_mode(self):
        """Apply LoRA or SFT training mode."""
        training_mode = self.config.get("training_mode", "lora")
        mode = TrainingMode.from_string(training_mode)

        if mode == TrainingMode.LORA:
            if not PEFT_AVAILABLE:
                logger.warning("PEFT not available, falling back to SFT")
                return

            lora_cfg = self.config.get("lora", {})
            lora_config = create_lora_config_from_dict(dict(lora_cfg))

            self.model = apply_lora_to_model(
                self.model,
                lora_config,
                verbose=True,
            )
            logger.info("Applied LoRA adapters to model")
        else:
            logger.info("Using SFT (full fine-tuning) mode")

    def _apply_freeze_modules(self):
        """Freeze specified modules."""
        freeze_modules = self.config.trainer.get("freeze_modules", "")

        if freeze_modules:
            self.model = self.freeze_backbones(
                self.model,
                freeze_modules=freeze_modules,
            )

    def _init_checkpointing(self):
        """Initialize checkpoint directory."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # Handle resume
        pretrained_checkpoint = self.config.trainer.get("pretrained_checkpoint", None)
        is_resume = self.config.trainer.get("is_resume", False)

        if is_resume:
            resume_path, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_path:
                self.model = self.load_pretrained_backbones(self.model, resume_path)
                logger.info(f"Resumed from {resume_path} at step {self.completed_steps}")
        elif pretrained_checkpoint:
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint)
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}")

    def _init_wandb(self):
        """Initialize Weights & Biases."""
        if self.accelerator.is_main_process:
            try:
                wandb_dir = os.path.join(self.config.output_dir, "wandb")
                os.makedirs(wandb_dir, exist_ok=True)
                entity = self.config.get("wandb_entity", None)
                if entity == "null" or entity is None:
                    entity = None
                wandb.init(
                    name=self.config.run_id,
                    dir=wandb_dir,
                    project=self.config.wandb_project,
                    entity=entity,
                    group="uav-vla-train",
                    config=OmegaConf.to_container(self.config, resolve=True),
                )
                logger.info(f"WandB initialized: project={self.config.wandb_project}, run={self.config.run_id}")
            except Exception as e:
                logger.warning(f"WandB init failed: {e}. Falling back to JSONL-only logging.")
                # Remove wandb from trackers so we don't try to log to it
                if hasattr(self.config, 'trackers'):
                    trackers = list(self.config.get("trackers", []))
                    if "wandb" in trackers:
                        trackers.remove("wandb")
                    # Store as a simple flag since OmegaConf may be read-only
                    self._wandb_enabled = False
                    return
            self._wandb_enabled = True

    def train(self):
        """
        执行主训练循环 (适配 Map-style Dataset + Drop Last)。

        训练流程:
            1. 显式判断训练模式 (Epoch vs Steps)
            2. 计算精确的训练总步数 (Total Steps)
            3. 初始化进度条
            4. 循环获取 batch -> _train_step -> 评估 -> 保存
        """
        self._log_training_config()

        # 创建训练数据迭代器
        train_iter = iter(self.train_dataloader)
        epoch_count = 0

        # 获取分布式训练参数，用于计算真实的 steps
        num_devices = self.accelerator.num_processes
        per_device_batch_size = self.config.datasets.vla_data.per_device_batch_size
        grad_accum_steps = self.config.trainer.gradient_accumulation_steps
        
        # 获取数据集总长度
        try:
            total_dataset_len = len(self.train_dataloader.dataset)
        except (TypeError, AttributeError):
            total_dataset_len = 0
            logger.warning("Could not determine dataset length (Streaming?)")

        # ================= [修改点] 显式判断训练模式 =================
        # 逻辑：只要 config 中显式配置了 epochs 且大于 0，就优先使用 Epoch 模式
        # 否则使用 Steps 模式
        target_epochs_cfg = self.config.trainer.get("epochs", 0)
        target_epochs = int(target_epochs_cfg) if target_epochs_cfg is not None else 0
        use_epoch_mode = target_epochs > 0
        
        total_steps = 0

        if use_epoch_mode:
            logger.info(f"Training Mode: EPOCHS (Target: {target_epochs} epochs)")
            
            # 1. 计算每个 Epoch 的有效 Step 数
            # 公式: len // (bs * gpus) // accum
            # 必须使用 floor div (//) 因为 DataLoader 设置了 drop_last=True
            global_batch_size = per_device_batch_size * num_devices
            
            # 计算不做梯度累积时的 batch 数
            num_batches_per_epoch = total_dataset_len // global_batch_size
            
            # 计算做梯度累积后的 optimizer step 数
            steps_per_epoch = num_batches_per_epoch // grad_accum_steps
            
            if steps_per_epoch == 0:
                raise ValueError(f"Batch size too large for dataset! steps_per_epoch is 0. "
                                 f"Data: {total_dataset_len}, GlobalBS: {global_batch_size}, Accum: {grad_accum_steps}")

            # 2. 计算总步数
            total_steps = steps_per_epoch * target_epochs
            
            # [重要] 强制更新 max_train_steps，确保 Scheduler 能够正确衰减到 0
            self.config.trainer.max_train_steps = total_steps
            
            logger.info(f"  - Dataset Len:   {total_dataset_len}")
            logger.info(f"  - Steps/Epoch:   {steps_per_epoch} (drop_last=True)")
            logger.info(f"  - Total Steps:   {total_steps} (Overwrite max_train_steps)")
            
        else:
            # Step 模式：直接读取 max_train_steps
            total_steps = self.config.trainer.max_train_steps
            logger.info(f"Training Mode: STEPS (Target: {total_steps} steps)")

        # ==========================================================

        # 初始化进度条
        progress_bar = tqdm(
            total=total_steps,
            disable=not self.accelerator.is_local_main_process,
            desc="Training",
            initial=self.completed_steps # 支持断点续训显示正确进度
        )

        # 主训练循环
        while True:
            # 检查停止条件 (严格基于 Steps)
            if self.completed_steps >= total_steps:
                logger.info(f"Reached max training steps ({total_steps}), stopping training")
                break

            # 取一个 batch
            try:
                batch = next(train_iter)
            except StopIteration:
                # Epoch 结束，重置迭代器
                epoch_count += 1
                logger.info(f"Epoch {epoch_count} completed at step {self.completed_steps}")
                
                # 如果是 Epoch 模式，且已经跑够了，循环会在开头的 if break 跳出
                # 但为了防止某些极端情况（如drop_last导致步数微差），这里重新创建迭代器
                train_iter = iter(self.train_dataloader)
                batch = next(train_iter)

            # 单步训练 — 返回损失指标字典
            t_start = time.perf_counter()
            
            # _train_step 内部处理了 forward/backward/optimizer.step
            step_metrics = self._train_step(batch)

            t_end = time.perf_counter()

            # 梯度同步完成后更新步数计数
            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1

                # 更新深度损失管理器步数
                if self.depth_loss_manager is not None:
                    self.depth_loss_manager.step()

            step_metrics["train_time"] = t_end - t_start

            # 统计连续数值异常跳步次数，超过阈值直接中止训练，避免长时间空转。
            non_finite_skip = float(step_metrics.get("train/non_finite_skip", 0.0))
            if non_finite_skip > 0.5:
                self.non_finite_skip_streak += 1
            else:
                self.non_finite_skip_streak = 0
            step_metrics["train/non_finite_skip_streak"] = float(self.non_finite_skip_streak)
            if self.non_finite_skip_streak >= self.max_non_finite_skip_streak:
                logger.error(
                    "Aborting training: consecutive non-finite skip streak reached %s "
                    "(threshold=%s) at step %s.",
                    self.non_finite_skip_streak,
                    self.max_non_finite_skip_streak,
                    self.completed_steps,
                )
                self._log_metrics(step_metrics)
                break

            # 定期在验证集上评估
            if self.completed_steps % self.config.trainer.eval_interval == 0:
                # 显式清理缓存，防止评估 OOM
                torch.cuda.empty_cache()
                
                eval_metrics = self._evaluate()
                step_metrics.update(eval_metrics)

                # 检查并保存最优检查点
                self._update_best_checkpoint(eval_metrics)
                
                # 显式释放
                del eval_metrics

            # 记录日志
            self._log_metrics(step_metrics)

            # 定期保存检查点
            if self.completed_steps % self.config.trainer.save_interval == 0:
                self._save_checkpoint()

            # [优化] 显式释放变量，辅助 GC
            del batch
            del step_metrics

            # 防止长时间训练内存缓慢泄漏
            if self.completed_steps % 100 == 0:
                gc.collect()

        # 训练结束
        progress_bar.close()
        self._finalize_training()

    def _train_step(self, batch: List[Dict]) -> Dict[str, float]:
        """
        执行单步训练。

        数据流 / Data Flow:
            batch: List[Dict] — 每个 dict 包含 image, lang, state, action
              ├─ image:  List[PIL.Image]      — 无人机摄像头图像
              ├─ lang:   str                  — 自然语言指令
              ├─ state:  np.ndarray [1, D]    — 当前观测状态
              └─ action: np.ndarray [H, D]    — 未来 H 步观测轨迹 (ground truth)

            output_dict = model.forward(batch)
              → FlowMatching 模式: 返回 {action_loss: scalar}
                FlowMatching 内部已计算 MSE 损失, 直接使用
              → 直接回归模式: 返回 {pred_actions: [B, H, D]}
                需要通过 LossManager 计算多项损失

            对于非 FlowMatching 模式:
              pred_actions:   [B, H, D] — 模型预测的未来轨迹
              target_actions: [B, H, D] — 从 batch 中提取的真值轨迹
              loss_dict = loss_manager(pred, target) → {total_loss, loss_base, loss_rmse, ...}

        Args:
            batch: 训练样本列表, 每个元素为包含 image/lang/state/action 的字典

        Returns:
            metrics: 损失指标字典, key 格式为 "train/loss_name"
        """
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()
            step_skipped_non_finite = False

            # 前向传播 — 仅在 CUDA 上启用 bfloat16 autocast
            autocast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.accelerator.device.type == "cuda"
                else nullcontext()
            )
            with autocast_ctx:
                # V2 dataloader格式转换：将批次字典转换为字典列表（V1格式）
                # V2 额外传递 history_actions [B,K,D] 和 action_mask [B,H]
                action_mask_batch = None
                if isinstance(batch, dict) and "image" in batch and isinstance(batch["image"], list):
                    batch_size = len(batch["image"])
                    if "action_mask" in batch and batch["action_mask"] is not None:
                        action_mask_batch = batch["action_mask"]  # [B, H] tensor
                    examples = []
                    for i in range(batch_size):
                        example = {
                            "image": batch["image"][i],
                            "lang": batch["lang"][i],
                            "action": batch["action"][i].cpu().numpy(),
                        }
                        if "state" in batch:
                            example["state"] = batch["state"][i].cpu().numpy()
                        if "history_actions" in batch:
                            example["history_actions"] = batch["history_actions"][i].cpu().numpy()
                        if "prompt_context" in batch:
                            example["prompt_context"] = batch["prompt_context"][i]
                        examples.append(example)
                    batch = examples

                # 模型前向: images + instructions → VLM → ActionHead → 预测/损失
                output_dict = self.model.forward(batch, action_mask=action_mask_batch)

                # ───── 损失计算 ─────
                # GR00T (FlowMatching): 返回 {action_loss} — 分量加权已在模型内完成
                # OFT (MLP):            返回 {action_loss, pred_actions, actions_target}
                #
                # 两种模型都走 action_loss 主路径;
                # 当模型额外返回 pred_actions 时，叠加 LossManager 辅助损失
                # (endpoint / smoothness / physics / directional)

                loss_dict = {k: v for k, v in output_dict.items() if "loss" in k.lower()}
                for k, v in output_dict.items():
                    if k.startswith("mask_") or k.startswith("diag_"):
                        loss_dict[k] = v
                if "total_loss" not in loss_dict:
                    loss_dict["total_loss"] = loss_dict.get("action_loss", torch.tensor(0.0))
                total_loss = loss_dict["total_loss"]
                main_loss = total_loss

                # Mask diagnostics: verify tail-padding validity mask is actually flowing through training.
                if action_mask_batch is not None:
                    mask_tensor = action_mask_batch.float()
                    loss_dict.setdefault("mask_valid_ratio", mask_tensor.mean())
                    loss_dict.setdefault("mask_valid_steps", mask_tensor.sum())
                    loss_dict.setdefault(
                        "mask_total_steps",
                        torch.tensor(float(mask_tensor.numel()), device=mask_tensor.device),
                    )
                elif self.config.data.get("enable_tail_padding", False):
                    # Explicitly record missing mask when tail padding is enabled by config.
                    loss_dict.setdefault("mask_valid_ratio", torch.tensor(1.0))

                # 辅助损失: 仅当模型返回 pred_actions 时计算 (OFT)
                pred_actions = output_dict.get("pred_actions")
                if pred_actions is not None and self.loss_manager is not None:
                    actions_target = output_dict.get("actions_target")
                    if actions_target is None:
                        actions_target = torch.tensor(
                            [ex["action"] for ex in batch],
                            device=pred_actions.device, dtype=pred_actions.dtype,
                        )
                    action_mask_for_loss = output_dict.get("action_mask_cropped")
                    aux_loss_dict = self.loss_manager(
                        pred_actions, actions_target, mask=action_mask_for_loss)
                    aux_weight = self.config.loss.get("lambda_auxiliary", 0.5)
                    aux_total = aux_loss_dict.get("total_loss", 0.0)
                    normalize_main_aux = bool(
                        self.config.loss.get("normalize_main_aux_by_weight_sum", True)
                    )
                    if normalize_main_aux:
                        main_weight = 1.0
                        total_loss = (
                            main_weight * main_loss + aux_weight * aux_total
                        ) / (main_weight + aux_weight + 1e-8)
                        loss_dict["diag_main_aux_weight_sum"] = float(main_weight + aux_weight)
                    else:
                        total_loss = total_loss + aux_weight * aux_total
                    lambda_map = {
                        "loss_base": "lambda_base",
                        "loss_rmse": "lambda_rmse",
                        "loss_endpoint": "lambda_endpoint",
                        "loss_smoothness": "lambda_smoothness",
                        "loss_jerk": "lambda_jerk",
                        "loss_physics": "lambda_physics",
                        "loss_directional": "lambda_directional",
                    }
                    for k, v in aux_loss_dict.items():
                        if k != "total_loss":
                            loss_dict[f"aux_{k}"] = v
                            lambda_key = lambda_map.get(k)
                            if lambda_key is not None:
                                lambda_val = float(self.config.loss.get(lambda_key, 1.0))
                                loss_dict[f"aux_weighted_{k}"] = v * (aux_weight * lambda_val)
                    loss_dict["aux_total"] = aux_total
                    loss_dict["aux_weight"] = float(aux_weight)
                    loss_dict["main_loss"] = main_loss
                    loss_dict["total_loss"] = total_loss

                # Depth-Expert损失计算（如果启用）
                if self.depth_expert_wrapper is not None and self.depth_loss_manager is not None:
                    # 提取深度图和时间戳（如果有）
                    depth_images = None
                    timesteps = None

                    # 检查batch中是否有深度图
                    if len(batch) > 0 and "depth_image" in batch[0]:
                        # 假设depth_image已经是tensor或PIL Image
                        depth_images = torch.stack([
                            torch.tensor(ex["depth_image"], device=self.accelerator.device)
                            if not isinstance(ex["depth_image"], torch.Tensor)
                            else ex["depth_image"].to(self.accelerator.device)
                            for ex in batch
                        ])

                    # 检查是否有时间戳
                    if len(batch) > 0 and "timestep" in batch[0]:
                        timesteps = torch.tensor([ex["timestep"] for ex in batch],
                                                device=self.accelerator.device)

                    # 获取VLM输出的RGB特征（需要从模型中提取）
                    # 注意：这里需要模型支持返回中间特征
                    if "vl_embs" in output_dict or hasattr(self.model, 'get_vl_embeddings'):
                        rgb_features = output_dict.get("vl_embs")
                        if rgb_features is None and hasattr(self.model, 'get_vl_embeddings'):
                            rgb_features = self.model.get_vl_embeddings(batch)

                        if rgb_features is not None:
                            # Depth-Expert前向传播
                            depth_output = self.depth_expert_wrapper(
                                rgb_features=rgb_features,
                                depth_images=depth_images,
                                timesteps=timesteps,
                            )

                            # 计算深度损失
                            if "target_indices" in depth_output:
                                depth_loss, depth_weight = self.depth_loss_manager.compute_loss(
                                    depth_output["depth_logits"],
                                    depth_output["target_indices"],
                                )

                                # 添加深度损失到总损失
                                total_loss = total_loss + depth_loss
                                loss_dict["depth_loss"] = depth_loss
                                loss_dict["depth_weight"] = depth_weight
                                loss_dict["total_loss"] = total_loss

                # 记录 loss>1 的样本（用于分析高损失样本）
                if total_loss.item() > 1.0:
                    import json
                    import datetime
                    import os

                    # 获取输出模式（PW 或 PWVA）
                    output_mode = self.config.loss.get("output_mode", "unknown")

                    # 记录文件路径
                    high_loss_log = os.path.join(self.config.run_root_dir, self.config.run_id, "high_loss_samples.jsonl")

                    # 确保目录存在
                    os.makedirs(os.path.dirname(high_loss_log), exist_ok=True)

                    # 记录每个样本的信息
                    for i, ex in enumerate(batch):
                        record = {
                            "timestamp": datetime.datetime.now().isoformat(),
                            "step": self.completed_steps,
                            "batch_idx": i,
                            "total_loss": total_loss.item(),
                            "output_mode": output_mode,
                            "traj_id": ex.get("traj_id", "unknown"),
                            "step_idx": ex.get("step_idx", -1),
                        }

                        # 添加子损失信息（如果有）
                        for k, v in loss_dict.items():
                            if k != "total_loss":
                                if torch.is_tensor(v):
                                    record[k] = v.detach().item()
                                else:
                                    record[k] = v

                        # 追加到文件
                        with open(high_loss_log, "a") as f:
                            f.write(json.dumps(record) + "\n")

            # 数值稳定性保护：若 loss 已非有限值，直接跳过该步更新，避免污染参数。
            if not torch.isfinite(total_loss):
                step_skipped_non_finite = True
                logger.error(
                    "Non-finite total_loss detected at step %s. "
                    "Skipping optimizer step to prevent parameter corruption.",
                    self.completed_steps,
                )
                # 保留原始 loss 观测（便于排查），并显式标记该步被跳过。
                loss_dict["non_finite_skip"] = torch.tensor(1.0, device=total_loss.device)
                self.optimizer.zero_grad(set_to_none=True)
            else:
                # 反向传播 — 通过 Accelerator 处理分布式梯度同步
                self.accelerator.backward(total_loss)

                # 梯度裁剪 — 防止梯度爆炸，并记录梯度范数用于诊断
                grad_norm = None
                if self.config.trainer.gradient_clipping:
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.trainer.gradient_clipping,
                    )
                    loss_dict["grad_norm"] = grad_norm

                # 若梯度范数已非有限值，跳过参数更新，避免写入 NaN/Inf 参数
                grad_norm_non_finite = False
                if grad_norm is not None:
                    grad_norm_tensor = (
                        grad_norm
                        if torch.is_tensor(grad_norm)
                        else torch.tensor(float(grad_norm), device=total_loss.device)
                    )
                    grad_norm_non_finite = not torch.isfinite(grad_norm_tensor)
                if grad_norm_non_finite:
                    step_skipped_non_finite = True
                    logger.error(
                        "Non-finite grad_norm detected at step %s. "
                        "Skipping optimizer step to prevent parameter corruption.",
                        self.completed_steps,
                    )
                    loss_dict["non_finite_skip"] = torch.tensor(1.0, device=total_loss.device)
                    self.optimizer.zero_grad(set_to_none=True)
                else:
                    loss_dict.setdefault(
                        "non_finite_skip",
                        torch.tensor(0.0, device=total_loss.device),
                    )
                    # 参数更新
                    self.optimizer.step()
                    self.lr_scheduler.step()

            if step_skipped_non_finite:
                # 跳步情况下也提供明确标记，便于 JSONL/WandB 追踪
                loss_dict.setdefault(
                    "non_finite_skip",
                    torch.tensor(1.0, device=total_loss.device),
                )

            if not step_skipped_non_finite and "non_finite_skip" not in loss_dict:
                loss_dict["non_finite_skip"] = torch.tensor(0.0, device=total_loss.device)

        # 将损失值转换为可记录的指标 (tensor → float)
        # 使用detach()避免不必要的梯度图保留
        metrics = {}
        for k, v in loss_dict.items():
            if torch.is_tensor(v):
                metrics[f"train/{k}"] = v.detach().item()
            else:
                metrics[f"train/{k}"] = v

        # 显式释放中间变量，防止内存泄漏
        del output_dict, loss_dict, total_loss
        if 'pred_actions' in locals():
            del pred_actions
        if 'target_actions' in locals():
            del target_actions
        if 'depth_output' in locals():
            del depth_output
        if 'rgb_features' in locals():
            del rgb_features
        if 'depth_images' in locals():
            del depth_images
        if 'timesteps' in locals():
            del timesteps

        # 定期清理GPU缓存，防止内存碎片化
        if self.completed_steps % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()

        return metrics

    def _evaluate(self) -> Dict[str, float]:
        """
        在验证集上评估模型的轨迹预测质量。

        评估流程 / Evaluation Flow:
            1. model.predict_action(batch) → 使用 DDIM 采样生成预测轨迹
               输出: normalized_actions [B, H, D] — 归一化后的预测动作序列
            2. 收集所有验证 batch 的预测和真值
            3. trajectory_metrics.compute(all_preds, all_targets)
               输入: pred/target [N, H, D] (N = 验证集总样本数)
               输出: {ndtw_mean, ndtw_std, ate_mean, ate_std, fde_mean, fde_std, dtw_mean, dtw_std}

        Returns:
            eval_metrics: 前缀为 "eval/" 的指标字典, 如 eval/ndtw_mean, eval/ate_mean 等
        """
        if self.val_dataloader is None:
            return {}

        self.model.eval()  # 切换到评估模式 (关闭 dropout 等)
        all_preds = []     # 收集所有预测轨迹
        all_targets = []   # 收集所有真值轨迹
        all_metadata = []  # 收集样本元数据 (traj_id, step_idx) 用于 bad case 分析
        max_eval_batches = 50  # 限制评估 batch 数, 防止 OOM

        try:
            with torch.no_grad():  # 评估阶段不计算梯度
                for batch_idx, batch in enumerate(self.val_dataloader):
                    if batch_idx >= max_eval_batches:
                        break

                    try:
                        # V2 dataloader格式转换：将批次字典转换为字典列表（V1格式）
                        if isinstance(batch, dict) and "image" in batch and isinstance(batch["image"], list):
                            batch_size = len(batch["image"])
                            examples = []
                            for i in range(batch_size):
                                example = {
                                    "image": batch["image"][i],
                                    "lang": batch["lang"][i],
                                    "action": batch["action"][i].cpu().numpy() if torch.is_tensor(batch["action"][i]) else batch["action"][i],
                                }
                                if "state" in batch:
                                    example["state"] = batch["state"][i].cpu().numpy() if torch.is_tensor(batch["state"][i]) else batch["state"][i]
                                if "history_actions" in batch:
                                    example["history_actions"] = (
                                        batch["history_actions"][i].cpu().numpy()
                                        if torch.is_tensor(batch["history_actions"][i])
                                        else batch["history_actions"][i]
                                    )
                                if "prompt_context" in batch:
                                    example["prompt_context"] = batch["prompt_context"][i]
                                if "traj_id" in batch:
                                    if isinstance(batch["traj_id"], (list, torch.Tensor)):
                                        traj_id = batch["traj_id"][i]
                                    else:
                                        traj_id = batch["traj_id"]
                                    # Convert tensor to Python native type
                                    if torch.is_tensor(traj_id):
                                        traj_id = traj_id.item() if traj_id.numel() == 1 else str(traj_id.cpu().tolist())
                                    example["traj_id"] = traj_id
                                if "step_idx" in batch:
                                    if isinstance(batch["step_idx"], (list, torch.Tensor)):
                                        step_idx = batch["step_idx"][i]
                                    else:
                                        step_idx = batch["step_idx"]
                                    # Convert tensor to Python native type
                                    if torch.is_tensor(step_idx):
                                        step_idx = int(step_idx.item())
                                    example["step_idx"] = step_idx
                                examples.append(example)
                            batch = examples

                        # 使用 DDIM 采样器预测动作序列 (比完整扩散更快)
                        output_dict = self.model.predict_action(
                            examples=batch,
                            use_ddim=True,       # 使用 DDIM 加速采样
                            num_ddim_steps=10,   # DDIM 采样步数
                        )

                        # 提取预测轨迹 [B, H, D] 和真值轨迹 [B, H, D]
                        pred_actions = output_dict.get("normalized_actions")  # 模型输出的归一化预测 [B, H, D]
                        target_actions = np.array([ex["action"] for ex in batch])  # 真值轨迹 [B, H, D]

                        if pred_actions is not None:
                            # 显式转换为CPU/numpy，避免隐式GPU→CPU转换导致kernel同步
                            if torch.is_tensor(pred_actions):
                                pred_actions = pred_actions.detach().cpu().numpy()
                            all_preds.append(pred_actions)
                            all_targets.append(target_actions)

                            # 收集样本元数据 (traj_id, step_idx) 用于 bad case 分析
                            for ex in batch:
                                all_metadata.append({
                                    "traj_id": ex.get("traj_id", "unknown"),
                                    "step_idx": ex.get("step_idx", -1),
                                })

                        # 立即释放output_dict，防止内存累积
                        del output_dict
                        if 'pred_actions' in locals():
                            del pred_actions
                        if 'target_actions' in locals():
                            del target_actions

                    except Exception as e:
                        logger.warning(f"Eval batch {batch_idx} failed: {e}")
                        continue

                    # 更频繁的内存清理，防止评估阶段OOM
                    if batch_idx % 5 == 0:
                        gc.collect()
                        torch.cuda.empty_cache()

        except Exception as e:
            logger.warning(f"Evaluation failed: {e}")
        finally:
            self.model.train()  # 切回训练模式
            torch.cuda.empty_cache()

        # 拼接所有验证 batch 的预测和真值
        if all_preds:
            all_preds = np.concatenate(all_preds, axis=0)    # [N, H, D] (N = 总验证样本数)
            all_targets = np.concatenate(all_targets, axis=0)  # [N, H, D]

            # 计算轨迹评估指标: DTW, NDTW, ATE, FDE (逐样本计算后取均值和标准差)
            # 启用 return_per_sample 以获取每个样本的指标, 用于 bad case 分析
            metrics = self.trajectory_metrics.compute(
                all_preds, all_targets, return_per_sample=True
            )

            logger.info(f"Eval on {len(all_preds)} samples: " +
                        ", ".join([f"{k}={v:.4f}" for k, v in metrics.items() if not k.startswith("per_sample")]))

            # Bad case 分析: 识别 NDTW 最低的样本并保存详细信息
            if "per_sample_ndtw" in metrics and len(all_metadata) == len(all_preds):
                self._save_bad_cases(
                    all_preds=all_preds,
                    all_targets=all_targets,
                    all_metadata=all_metadata,
                    per_sample_metrics={
                        "ndtw": metrics["per_sample_ndtw"],
                        "dtw": metrics["per_sample_dtw"],
                        "ate": metrics["per_sample_ate"],
                        "fde": metrics["per_sample_fde"],
                    },
                    step=self.completed_steps,
                )

            # 移除 per_sample 字段, 仅保留聚合指标用于日志记录
            metrics_for_logging = {k: v for k, v in metrics.items() if not k.startswith("per_sample")}

            # 添加 eval/ 前缀用于 WandB 分组显示
            return {f"eval/{k}": v for k, v in metrics_for_logging.items()}

        return {}

    def _save_bad_cases(
        self,
        all_preds: np.ndarray,
        all_targets: np.ndarray,
        all_metadata: List[Dict],
        per_sample_metrics: Dict[str, List[float]],
        step: int,
        top_k: int = 20,
    ):
        """
        保存 NDTW 最低的 bad cases 到 JSONL 文件。

        Save bad cases (lowest NDTW samples) to JSONL file for analysis.

        Args:
            all_preds: 所有预测轨迹 [N, H, D]
            all_targets: 所有真值轨迹 [N, H, D]
            all_metadata: 样本元数据列表 (traj_id, step_idx)
            per_sample_metrics: 每个样本的指标 {ndtw, dtw, ate, fde}
            step: 当前训练步数
            top_k: 保存最差的 K 个样本
        """
        import json
        from pathlib import Path

        # 根据 NDTW 排序 (降序, 最差的在前)
        # nDTW 越高越好 (1=完美匹配), 所以最差的样本是 nDTW 最低的
        ndtw_scores = per_sample_metrics["ndtw"]
        sorted_indices = np.argsort(ndtw_scores)  # 升序排序, nDTW 最低的在前
        bad_case_indices = sorted_indices[:top_k]  # 取 nDTW 最低的 top_k 个样本

        # 构造 bad cases 列表
        bad_cases = []
        for idx in bad_case_indices:
            idx = int(idx)
            bad_case = {
                "sample_idx": idx,
                "traj_id": all_metadata[idx]["traj_id"],
                "step_idx": all_metadata[idx]["step_idx"],
                "metrics": {
                    "ndtw": float(ndtw_scores[idx]),
                    "dtw": float(per_sample_metrics["dtw"][idx]),
                    "ate": float(per_sample_metrics["ate"][idx]),
                    "fde": float(per_sample_metrics["fde"][idx]),
                },
                "predicted_trajectory": all_preds[idx].tolist(),  # [H, D]
                "ground_truth_trajectory": all_targets[idx].tolist(),  # [H, D]
            }
            bad_cases.append(bad_case)

        # 保存到 JSONL 文件
        output_dir = Path(self.config.run_root_dir) / self.config.run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"bad_cases_step{step}.jsonl"

        with open(output_file, "w") as f:
            for case in bad_cases:
                f.write(json.dumps(case, ensure_ascii=False) + "\n")

        logger.info(f"Saved {len(bad_cases)} bad cases to {output_file}")
        logger.info(f"Worst NDTW: {bad_cases[0]['metrics']['ndtw']:.4f}, " +
                    f"Best of worst: {bad_cases[-1]['metrics']['ndtw']:.4f}")

    def _update_best_checkpoint(self, eval_metrics: Dict[str, float]):
        """
        根据主指标更新最优检查点。

        最优模型选择逻辑 / Best Model Selection Logic:
            1. 从 eval_metrics 中提取主指标 (默认: ndtw_mean)
            2. 首次评估时直接设为最优
            3. 后续评估根据 primary_metric_mode 判断:
               - mode="max": 当前值 > 历史最优 → 更新 (如 NDTW, 越高越好)
               - mode="min": 当前值 < 历史最优 → 更新 (如 ATE/FDE, 越低越好)
            4. 若为最优, 保存 LoRA adapter + 可训练权重 + best_info.json 元数据
        """
        metric_key = f"eval/{self.primary_metric}"
        if metric_key not in eval_metrics:
            return

        current_value = eval_metrics[metric_key]
        is_better = False

        if self.best_metric is None:
            # 首次评估, 直接设为最优
            is_better = True
        elif self.primary_metric_mode == "max":
            # NDTW 等指标: 越大越好
            is_better = current_value > self.best_metric
        else:
            # ATE/FDE 等指标: 越小越好
            is_better = current_value < self.best_metric

        if is_better:
            self.best_metric = current_value       # 更新最优指标值
            self.best_step = self.completed_steps   # 记录最优步数

            # 仅在主进程保存最优检查点 (避免多进程冲突)
            if self.accelerator.is_main_process:
                best_path = os.path.join(self.checkpoint_dir, "best_model")
                os.makedirs(best_path, exist_ok=True)

                # 保存 LoRA adapter 权重 (仅低秩矩阵, 体积小)
                self._save_lora_adapter(best_path)
                # 保存非 LoRA 可训练权重 (action_model, projector 等)
                self._save_trainable_weights(best_path)

                # 保存最优模型元数据 (步数、指标名、指标值)
                with open(os.path.join(best_path, "best_info.json"), "w") as f:
                    json.dump({
                        "step": self.best_step,
                        "metric": self.primary_metric,
                        "value": self.best_metric,
                    }, f, indent=2)

                logger.info(f"New best model! {self.primary_metric}={self.best_metric:.4f} at step {self.best_step}")

    def _log_metrics(self, metrics: Dict[str, float]):
        """Log metrics to WandB, JSONL file, and console."""
        if self.completed_steps % self.config.trainer.logging_frequency != 0:
            return

        if not self.accelerator.is_main_process:
            return

        # Add learning rate(s): keep legacy key + per-param-group diagnostics.
        lrs = self.lr_scheduler.get_last_lr()
        if lrs:
            metrics["learning_rate"] = float(lrs[0])  # legacy key
            for i, lr in enumerate(lrs):
                group_name = self.optimizer.param_groups[i].get("name", f"group_{i}")
                group_name = str(group_name).replace(".", "_")
                metrics[f"learning_rate/{group_name}"] = float(lr)
        metrics["step"] = self.completed_steps
        metrics["timestamp"] = time.time()

        # Log to WandB if enabled
        if getattr(self, '_wandb_enabled', False):
            wandb.log(metrics, step=self.completed_steps)

        # Log to JSONL file (always)
        jsonl_path = os.path.join(self.config.output_dir, "training_log.jsonl")
        with open(jsonl_path, "a") as f:
            # Convert any non-serializable values
            log_entry = {}
            for k, v in metrics.items():
                if isinstance(v, (int, float, str, bool)):
                    log_entry[k] = v
                elif torch.is_tensor(v):
                    log_entry[k] = v.item()
                else:
                    log_entry[k] = str(v)
            f.write(json.dumps(log_entry) + "\n")

        # Console log
        loss_str = ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()
                              if "loss" in k.lower()])
        eval_str = ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()
                              if k.startswith("eval/")])
        log_parts = [f"Step {self.completed_steps}"]
        if loss_str:
            log_parts.append(loss_str)
        if eval_str:
            log_parts.append(eval_str)
        logger.info(" | ".join(log_parts))

    def _save_lora_adapter(self, save_dir: str) -> bool:
        """Save LoRA adapter weights. Returns True if successful."""
        def _normalize_str_list(value):
            """Normalize list-like/serialized list fields to plain list[str]."""
            import ast
            from collections.abc import Sequence

            out = []

            def _push(v):
                if v is None:
                    return
                if isinstance(v, set):
                    for item in sorted(v, key=lambda x: str(x)):
                        _push(item)
                    return
                if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                    for item in v:
                        _push(item)
                    return
                if isinstance(v, str):
                    s = v.strip()
                    if not s:
                        return
                    if "\n" in s or s.startswith("- "):
                        for ln in s.splitlines():
                            ln = ln.strip()
                            if not ln:
                                continue
                            if ln.startswith("-"):
                                ln = ln[1:].strip()
                            _push(ln)
                        return
                    if (s[0], s[-1]) in {("{", "}"), ("[", "]"), ("(", ")")}:
                        try:
                            parsed = ast.literal_eval(s)
                        except Exception:
                            parsed = None
                        if isinstance(parsed, (set, list, tuple)):
                            _push(parsed)
                            return
                    out.append(s.strip("\"'"))
                    return
                txt = str(v).strip()
                if txt:
                    out.append(txt)

            _push(value)
            return list(dict.fromkeys(out))

        try:
            unwrapped = self.accelerator.unwrap_model(self.model)
        except Exception as e:
            logger.warning(f"accelerator.unwrap_model failed in LoRA save ({e}); fallback to manual unwrap.")
            unwrapped = self.model
            visited = set()
            while hasattr(unwrapped, "module") and id(unwrapped) not in visited:
                visited.add(id(unwrapped))
                unwrapped = unwrapped.module
        vlm = getattr(unwrapped, "qwen_vl_interface", None)
        if vlm is None or not hasattr(vlm, "save_pretrained"):
            return False

        try:
            # PEFT save_pretrained may fail if config contains non-serializable objects
            # (e.g., AccessTrackedConfig). Fix by temporarily cleaning the peft config.
            adapter_dir = os.path.join(save_dir, "lora_adapter")
            os.makedirs(adapter_dir, exist_ok=True)

            # Save adapter weights manually (more robust than save_pretrained)
            from peft import get_peft_model_state_dict
            lora_state = get_peft_model_state_dict(vlm)
            torch.save(lora_state, os.path.join(adapter_dir, "adapter_model.bin"))

            # Immediately cleanup lora_state
            del lora_state
            gc.collect()

            # Save adapter config as plain dict
            if hasattr(vlm, "peft_config"):
                for adapter_name, peft_cfg in vlm.peft_config.items():
                    cfg_dict = peft_cfg.to_dict()
                    # Keep LoRA key fields stable and HF-compatible.
                    for field_name in ("target_modules", "modules_to_save"):
                        if field_name in cfg_dict:
                            cfg_dict[field_name] = _normalize_str_list(cfg_dict[field_name])
                    # Clean any non-serializable values
                    clean_dict = {}
                    for k, v in cfg_dict.items():
                        try:
                            json.dumps(v)
                            clean_dict[k] = v
                        except (TypeError, ValueError):
                            clean_dict[k] = str(v)
                    with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as f:
                        json.dump(clean_dict, f, indent=2)

            logger.info(f"Saved LoRA adapter to {adapter_dir}")
            return True
        except Exception as e:
            logger.warning(f"Failed to save LoRA adapter: {e}")
            return False

    def _save_trainable_weights(self, save_dir: str):
        """Save non-LoRA trainable weights (action_model, projector, etc.)."""
        # Save action_model and other trainable modules that are not part of VLM
        # These are saved separately from LoRA adapter to ensure complete checkpoint
        try:
            try:
                unwrapped = self.accelerator.unwrap_model(self.model)
            except Exception as e:
                logger.warning(f"accelerator.unwrap_model failed in trainable save ({e}); fallback to manual unwrap.")
                unwrapped = self.model
                visited = set()
                while hasattr(unwrapped, "module") and id(unwrapped) not in visited:
                    visited.add(id(unwrapped))
                    unwrapped = unwrapped.module
            trainable_state = {}

            # Save action_model if it exists
            if hasattr(unwrapped, 'action_model'):
                trainable_state['action_model'] = unwrapped.action_model.state_dict()

            # Save projector if it exists and is not part of VLM
            if hasattr(unwrapped, 'projector'):
                trainable_state['projector'] = unwrapped.projector.state_dict()

            if trainable_state:
                trainable_path = os.path.join(save_dir, "trainable_weights.pt")
                torch.save(trainable_state, trainable_path)
                logger.info(f"Saved trainable weights ({', '.join(trainable_state.keys())}) to {trainable_path}")

                # Immediate cleanup
                del trainable_state
                gc.collect()
            else:
                logger.info("No additional trainable weights to save (all in LoRA adapter)")
        except Exception as e:
            logger.warning(f"Failed to save trainable weights: {e}")

    def _save_checkpoint(self):
        """Save training checkpoint (LoRA-only weights if using LoRA)."""
        if not self.accelerator.is_main_process:
            return

        # # Log memory before saving (if psutil available)
        # try:
        #     import psutil
        #     process = psutil.Process()
        #     mem_before = process.memory_info().rss / 1e9
        #     logger.info(f"Memory before checkpoint save: {mem_before:.2f} GB")
        # except ImportError:
        #     mem_before = None

        # # Force cleanup before saving
        # gc.collect()
        # torch.cuda.empty_cache()

        step_dir = os.path.join(
            self.checkpoint_dir,
            f"step_{self.completed_steps}"
        )
        os.makedirs(step_dir, exist_ok=True)

        # Save resolved config.yaml for eval scripts to load
        try:
            from starVLA.config.config_loader import save_config
            save_config(self.config, step_dir, "config.yaml")
            save_config(self.config, self.config.output_dir, "config.yaml")
        except Exception as e:
            logger.warning(f"Failed to save config.yaml: {e}")

        # Save LoRA adapter weights only (small) + action_model weights
        saved_lora = self._save_lora_adapter(step_dir)
        self._save_trainable_weights(step_dir)

        if not saved_lora:
            # WARNING: LoRA save failed - this should not happen in normal operation
            logger.error(f"LoRA save failed at step {self.completed_steps}! Skipping full model save to avoid OOM.")
            logger.error("Please check your LoRA configuration and model setup.")

        # Save optimizer and scheduler state for multi-stage training continuity
        # Can be disabled via config to reduce checkpoint size
        save_optimizer = self.config.trainer.get("save_optimizer_state", False)

        if save_optimizer:
            training_state = {
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.lr_scheduler.state_dict(),
                'completed_steps': self.completed_steps,
                'best_metric': self.best_metric,
                'best_step': self.best_step,
                'rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            training_state_path = os.path.join(step_dir, "training_state.pt")
            torch.save(training_state, training_state_path)
            logger.info(f"Saved training state (optimizer, scheduler, step={self.completed_steps}) to {training_state_path}")
        else:
            # Save minimal state without optimizer (for inference-only checkpoints)
            minimal_state = {
                'completed_steps': self.completed_steps,
                'best_metric': self.best_metric,
                'best_step': self.best_step,
            }
            minimal_state_path = os.path.join(step_dir, "training_state.pt")
            torch.save(minimal_state, minimal_state_path)
            logger.info(f"Saved minimal training state (no optimizer) to {minimal_state_path}")

        # # Log memory after saving (if psutil available)
        # if mem_before is not None:
        #     try:
        #         import psutil
        #         process = psutil.Process()
        #         mem_after = process.memory_info().rss / 1e9
        #         logger.info(f"Memory after checkpoint save: {mem_after:.2f} GB (delta: {mem_after - mem_before:+.2f} GB)")
        #     except ImportError:
        #         pass

        self.accelerator.wait_for_everyone()

    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint to resume multi-stage training.

        Args:
            checkpoint_path: Path to checkpoint directory (e.g., 'checkpoints/step_2000')
        """
        if not self.accelerator.is_main_process:
            return

        training_state_path = os.path.join(checkpoint_path, "training_state.pt")

        if not os.path.exists(training_state_path):
            logger.warning(f"Training state not found at {training_state_path}, starting from scratch")
            return

        logger.info(f"Loading training state from {training_state_path}")
        training_state = torch.load(training_state_path, map_location='cpu')

        # Load optimizer state
        self.optimizer.load_state_dict(training_state['optimizer_state_dict'])
        logger.info("Loaded optimizer state")

        # Load scheduler state
        self.lr_scheduler.load_state_dict(training_state['scheduler_state_dict'])
        logger.info("Loaded scheduler state")

        # Load training progress
        self.completed_steps = training_state['completed_steps']
        self.best_metric = training_state.get('best_metric')
        self.best_step = training_state.get('best_step', 0)
        logger.info(f"Resuming from step {self.completed_steps}, best_metric={self.best_metric}")

        # Load random state for reproducibility
        if 'rng_state' in training_state:
            torch.set_rng_state(training_state['rng_state'])
        if 'cuda_rng_state' in training_state and training_state['cuda_rng_state'] is not None:
            torch.cuda.set_rng_state_all(training_state['cuda_rng_state'])
        logger.info("Loaded random states")

        self.accelerator.wait_for_everyone()

    def _log_training_config(self):
        """Log training configuration."""
        if not self.accelerator.is_main_process:
            return

        logger.info("=" * 60)
        logger.info("UAV-VLA Training Configuration")
        logger.info("=" * 60)
        logger.info(f"  Training mode: {self.config.get('training_mode', 'lora')}")
        logger.info(f"  Max steps: {self.config.trainer.max_train_steps}")
        logger.info(f"  Batch size (per device): {self.config.datasets.vla_data.per_device_batch_size}")
        logger.info(f"  Total batch size: {self.total_batch_size}")
        logger.info(f"  Input mode: {self.config.datasets.vla_data.get('input_mode', 'PWVA')}")
        logger.info(f"  Output mode: {self.config.datasets.vla_data.get('output_mode', 'PWVA')}")
        logger.info(f"  Horizon: {self.config.datasets.vla_data.get('horizon', 10)}")
        logger.info(f"  Loss manager: {self.loss_manager}")
        logger.info(f"  Primary metric: {self.primary_metric}")
        logger.info("=" * 60)

    def _finalize_training(self):
        """Finalize training."""
        if self.accelerator.is_main_process:
            # Save final model (LoRA-only)
            final_path = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_path, exist_ok=True)

            self._save_lora_adapter(final_path)
            self._save_trainable_weights(final_path)

            # Save training summary
            summary = {
                "total_steps": self.completed_steps,
                "best_step": self.best_step,
                "best_metric": self.best_metric,
                "primary_metric": self.primary_metric,
            }
            with open(os.path.join(self.config.output_dir, "training_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)

            if self.best_metric is not None:
                logger.info(f"Training complete! Best {self.primary_metric}={self.best_metric:.4f} at step {self.best_step}")
            else:
                logger.info(f"Training complete! No evaluation metrics available (training may have ended before first evaluation).")

            if getattr(self, '_wandb_enabled', False):
                wandb.finish()

        self.accelerator.wait_for_everyone()


def setup_directories(cfg) -> Path:
    """Create output directory with timestamp to avoid overwriting previous runs."""
    import datetime

    # Add timestamp to run_id to preserve previous training runs
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id_with_timestamp = f"{cfg.run_id}_{timestamp}"

    cfg.output_dir = os.path.join(cfg.run_root_dir, run_id_with_timestamp)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)
        logger.info(f"Created output directory: {output_dir}")

    return output_dir


def build_model(cfg) -> torch.nn.Module:
    """Build model framework."""
    logger.info(f"Building model: {cfg.framework.name}")
    model = build_framework(cfg)
    return model


def prepare_data(cfg, accelerator) -> Tuple:
    """Prepare training and validation data."""
    data_cfg = dict(cfg.datasets.vla_data)

    # Check if using HuggingFace dataset
    dataset_py = data_cfg.get("dataset_py", "uav_datasets")
    use_hf_dataset = dataset_py == "hf_uav_datasets" or data_cfg.get("streaming", False)

    if use_hf_dataset and HF_DATASET_AVAILABLE:
        streaming_mode = data_cfg.get("streaming", False)
        logger.info(f"Using HuggingFace dataset (streaming={streaming_mode})")

        # Build HuggingFace datasets
        from torch.utils.data import DataLoader

        # Check dataset type (V1 or V2)
        dataset_type = cfg.get("data", {}).get("dataset_type", "hf_uav")
        logger.info(f"DEBUG: dataset_type = '{dataset_type}' (from cfg.data.dataset_type)")
        logger.info(f"DEBUG: cfg.data keys = {list(cfg.get('data', {}).keys())}")

        if dataset_type == "hf_uav_v2":
            logger.info("Using V2 data loader with history actions")

            # Import V2 data loader
            from starVLA.dataloader import hf_uav_dataset_v2

            # # Load global normalization statistics
            # import json
            # from pathlib import Path
            # stats_path = Path("global_stats.json")
            # if stats_path.exists():
            #     with open(stats_path, 'r') as f:
            #         stats_dict = json.load(f)
            #     global_stats = hf_uav_dataset_v2.GlobalNormalizationStats.from_dict(stats_dict)
            #     logger.info(f"Loaded global normalization statistics from {stats_path}")
            # else:
            #     logger.warning(f"Global stats file not found at {stats_path}, will compute on-the-fly")
            #     global_stats = None
            
            # 2026-02-26 修改 - 移除手动加载统计量，交由 Dataset 内部自动处理)
            global_stats = None  # 新的 Dataset 会自动在 data_dir 下查找 stats_{freq}hz.json
            logger.info("Global stats will be auto-loaded by Dataset from data_dir")

            # Create V2 dataset config
            v2_config = hf_uav_dataset_v2.HFUAVDatasetConfig(
                dataset_name=data_cfg.get("dataset_name", "AmurBear/uav-flow3"),
                data_dir=data_cfg.get("data_dir"), # 务必保证指向Disk
                hf_token=data_cfg.get("hf_token"),
                split=data_cfg.get("split", "train"),
                streaming=False,  # 强制关闭流式
                # streaming=data_cfg.get("streaming", False),  # Default to False for Map-style Dataset
                horizon=cfg.data.get("horizon", 16),
                history_window=cfg.data.get("history_window", 4),
                stride=cfg.data.get("stride", 1),
                use_depth=data_cfg.get("use_depth", False),
                max_samples=data_cfg.get("max_train_samples"),
                output_mode=data_cfg.get("output_mode", "PWVA"),
                shuffle_trajectories=data_cfg.get("shuffle_trajectories", True),
                frequency=cfg.data.get("frequency", data_cfg.get("frequency", 10)),
                use_delta_pos=cfg.data.get("use_delta_pos", True),
                use_delta_att=cfg.data.get("use_delta_att", True),
                enable_tail_padding=cfg.data.get("enable_tail_padding", True),
                normalize_actions=cfg.data.get("normalize_actions", True),
                norm_method="percentile",
                global_stats=None, # 让 Dataset 自动加载
            )

            train_dataset = hf_uav_dataset_v2.HFUAVDatasetV2(v2_config, cache_samples=False)

            # Val dataset with same config but caching enabled
            val_config = hf_uav_dataset_v2.HFUAVDatasetConfig(
                dataset_name=data_cfg.get("dataset_name", "AmurBear/uav-flow3"),
                data_dir=data_cfg.get("data_dir"),
                hf_token=data_cfg.get("hf_token"),
                split=data_cfg.get("split", "train"),
                streaming=data_cfg.get("streaming", False),  # Default to False for Map-style Dataset
                horizon=cfg.data.get("horizon", 16),
                history_window=cfg.data.get("history_window", 4),
                stride=cfg.data.get("stride", 1),
                use_depth=data_cfg.get("use_depth", False),
                max_samples=data_cfg.get("max_val_samples"),
                output_mode=data_cfg.get("output_mode", "PWVA"),
                shuffle_trajectories=False,  # No shuffle for val
                frequency=cfg.data.get("frequency", data_cfg.get("frequency", 10)),
                use_delta_pos=cfg.data.get("use_delta_pos", True),
                use_delta_att=cfg.data.get("use_delta_att", True),
                enable_tail_padding=cfg.data.get("enable_tail_padding", True),
                normalize_actions=cfg.data.get("normalize_actions", True),
                norm_method="percentile",
                global_stats=global_stats,
            )

            val_dataset = hf_uav_dataset_v2.HFUAVDatasetV2(val_config, cache_samples=True)

            _num_workers = cfg.datasets.vla_data.get("num_workers", 0)
            _common_loader_kwargs = dict(
                num_workers=_num_workers,
                pin_memory=True,
            )
            if _num_workers > 0:
                _common_loader_kwargs["persistent_workers"] = True
                _common_loader_kwargs["prefetch_factor"] = cfg.datasets.vla_data.get("prefetch_factor", 64)

            train_dataloader = DataLoader(
                train_dataset,
                batch_size=cfg.datasets.vla_data.per_device_batch_size,
                shuffle=True,
                collate_fn=hf_uav_dataset_v2.hf_uav_collate_fn_v2,
                **_common_loader_kwargs,
            )

            val_dataloader = DataLoader(
                val_dataset,
                batch_size=cfg.datasets.vla_data.per_device_batch_size,
                collate_fn=hf_uav_dataset_v2.hf_uav_collate_fn_v2,
                **_common_loader_kwargs,
            )

            logger.info(f"V2 dataset configured (horizon={cfg.data.get('horizon', 16)}, history_window={cfg.data.get('history_window', 4)})")
        else:
            pass
    #         logger.info("Using V1 data loader")

    #         # Determine delta mode and attitude inclusion based on state_manager config
    #         state_manager_cfg = cfg.get("state_manager", {})
    #         input_mode = state_manager_cfg.get("input_mode", "PVA")

    #         # If input_mode contains "W", use delta mode and include attitude
    #         use_delta_pos = "W" in input_mode
    #         use_delta_att = "W" in input_mode
    #         include_att = "W" in input_mode

    #         logger.info(f"State manager input_mode: {input_mode}")
    #         logger.info(f"  - use_delta_pos: {use_delta_pos}")
    #         logger.info(f"  - use_delta_att: {use_delta_att}")
    #         logger.info(f"  - include_att: {include_att}")

    #         train_dataset = hf_uav_dataset.get_hf_uav_dataset(
    #             dataset_name=data_cfg.get("dataset_name", "AmurBear/uav-flow3"),
    #             data_dir=data_cfg.get("data_dir"),
    #             hf_token=data_cfg.get("hf_token"),
    #             split=data_cfg.get("split", "train"),
    #             horizon=data_cfg.get("horizon", 10),
    #             max_samples=data_cfg.get("max_train_samples"),
    #             use_depth=data_cfg.get("use_depth", False),
    #             use_delta_pos=use_delta_pos,
    #             use_delta_att=use_delta_att,
    #             include_att=include_att,
    #         )

    #         val_dataset = hf_uav_dataset.get_hf_uav_dataset(
    #             dataset_name=data_cfg.get("dataset_name", "AmurBear/uav-flow3"),
    #             data_dir=data_cfg.get("data_dir"),
    #             hf_token=data_cfg.get("hf_token"),
    #             split=data_cfg.get("split", "train"),
    #             horizon=data_cfg.get("horizon", 10),
    #             max_samples=data_cfg.get("max_val_samples"),
    #             cache_samples=True,  # Cache val samples for deterministic evaluation
    #             use_depth=data_cfg.get("use_depth", False),
    #             use_delta_pos=use_delta_pos,
    #             use_delta_att=use_delta_att,
    #             include_att=include_att,
    #         )

    #         train_dataloader = DataLoader(
    #             train_dataset,
    #             batch_size=cfg.datasets.vla_data.per_device_batch_size,
    #             collate_fn=hf_uav_dataset.hf_uav_collate_fn,
    #             num_workers=cfg.datasets.vla_data.get("num_workers", 0),
    #             persistent_workers=True if cfg.datasets.vla_data.get("num_workers", 0) > 0 else False,
    #             prefetch_factor=cfg.datasets.vla_data.get("prefetch_factor", 64),
    #         )

    #         val_dataloader = DataLoader(
    #             val_dataset,
    #             batch_size=cfg.datasets.vla_data.per_device_batch_size,
    #             collate_fn=hf_uav_dataset.hf_uav_collate_fn,
    #             num_workers=cfg.datasets.vla_data.get("num_workers", 0),
    #             persistent_workers=True if cfg.datasets.vla_data.get("num_workers", 0) > 0 else False,
    #             prefetch_factor=cfg.datasets.vla_data.get("prefetch_factor", 64),
    #         )

    #     logger.info(f"HuggingFace dataset configured (streaming mode)")

    # else:
    #     logger.info("Using local UAV dataset")

    #     # Build train dataloader
    #     train_dataset = get_uav_dataset(data_cfg, mode="train")
    #     train_dataloader = build_uav_dataloader(
    #         data_cfg,
    #         mode="train",
    #         batch_size=cfg.datasets.vla_data.per_device_batch_size,
    #         num_workers=cfg.datasets.vla_data.get("num_workers", 4),
    #     )

    #     # Build val dataloader
    #     val_dataset = get_uav_dataset(data_cfg, mode="val")
    #     val_dataloader = build_uav_dataloader(
    #         data_cfg,
    #         mode="val",
    #         batch_size=cfg.datasets.vla_data.per_device_batch_size,
    #         num_workers=cfg.datasets.vla_data.get("num_workers", 4),
    #         shuffle=False,
    #     )

    #     # Try to get dataset length (may not be available for IterableDataset)
    #     try:
    #         train_len = len(train_dataset)
    #         val_len = len(val_dataset)
    #         logger.info(f"Train samples: {train_len}, Val samples: {val_len}")
    #     except TypeError:
    #         logger.info("Dataset length not available (streaming or iterable dataset)")

    return train_dataloader, val_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple:
    """Setup optimizer and learning rate scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.get("weight_decay", 1e-4),
        eps=cfg.trainer.optimizer.get("eps", 1e-8),
    )

    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=dict(cfg.trainer.get("scheduler_specific_kwargs", {})),
    )

    return optimizer, lr_scheduler


def main(cfg) -> None:
    """
    主训练入口 — 完整训练流程。

    完整流水线 / Full Pipeline:
        1. wrap_config(cfg)         — 包装配置对象, 支持访问追踪
        2. setup_directories(cfg)   — 创建输出目录和检查点目录
        3. build_model(cfg)         — 构建 VLA 模型 (Qwen VLM + FlowMatching/OFT 动作头)
        4. prepare_data(cfg)        — 加载 UAV 数据集, 构建 train/val DataLoader
        5. setup_optimizer_and_scheduler(model, cfg) — 创建 AdamW + cosine 学习率调度
        6. UAVVLATrainer(...)       — 实例化训练器, 整合模型/数据/优化器
        7. trainer.prepare_training() — 应用 LoRA/冻结模块/分布式准备/WandB 初始化
        8. trainer.train()          — 执行训练循环 (前向/反向/评估/保存)
    """
    logger.info("UAV-VLA Training :: Starting")

    # 包装配置 — 启用配置项访问追踪 (用于调试未使用的配置)
    cfg = wrap_config(cfg)

    # 创建输出目录: {run_root_dir}/{run_id}/checkpoints/
    output_dir = setup_directories(cfg)

    # 构建 VLA 模型 — 通过 build_framework 注册表选择模型架构
    model = build_model(cfg)

    # 准备数据 — 支持本地 CSV 数据集或 HuggingFace 流式数据集
    train_dataloader, val_dataloader = prepare_data(cfg, accelerator)
    
    # 1. 获取基础参数
    num_devices = accelerator.num_processes
    per_device_batch_size = cfg.datasets.vla_data.per_device_batch_size
    grad_accum_steps = cfg.trainer.gradient_accumulation_steps
    
    # 2. 获取 Dataset 实际长度
    # 注意: train_dataloader.dataset 是未经过分片的原始数据集
    total_dataset_len = len(train_dataloader.dataset)
    # 3. 计算每个 Epoch 的 Batch 数 (Loader Length)
    # 我们的 prepare_data 中设置了 drop_last=True
    # PyTorch DataLoader 的 len() 已经考虑了 drop_last 和 batch_size
    # 但我们需要考虑到 Accelerate 分布式训练会把数据切分到不同 GPU
    
    # 全局 Batch Size (不含梯度累积)
    global_batch_size_per_step = per_device_batch_size * num_devices
    
    # 每个 Epoch 产生的 Update 步数 (考虑梯度累积)
    # 使用 // 表示 floor除法，因为 drop_last=True
    steps_per_epoch = total_dataset_len // global_batch_size_per_step 
    steps_per_epoch = steps_per_epoch // grad_accum_steps
    # 防止步数为0
    if steps_per_epoch == 0:
        raise ValueError(f"Batch size too large! Dataset len {total_dataset_len} is smaller than global batch size {global_batch_size_per_step} * accum {grad_accum_steps}")
    # 4. 根据 Epochs 或 Max Steps 更新配置
    # 如果配置中指定了 epochs (通常 epochs 优先级高于 max_train_steps)
    if cfg.trainer.get("epochs", None) is not None:
        target_epochs = cfg.trainer.epochs
        calculated_total_steps = steps_per_epoch * target_epochs
        
        logger.info(f"Training Mode: EPOCHS ({target_epochs})")
        logger.info(f"  - Dataset Len: {total_dataset_len}")
        logger.info(f"  - Global Batch Size: {global_batch_size_per_step * grad_accum_steps}")
        logger.info(f"  - Steps per Epoch: {steps_per_epoch}")
        logger.info(f"  => Overwriting max_train_steps to: {calculated_total_steps}")
        
        # [关键] 覆盖 max_train_steps，供 LR Scheduler 使用
        cfg.trainer.max_train_steps = calculated_total_steps
        
    else:
        # 如果是基于 Steps 训练，反推 Epochs 供日志显示
        logger.info(f"Training Mode: STEPS ({cfg.trainer.max_train_steps})")
        est_epochs = cfg.trainer.max_train_steps / steps_per_epoch
        logger.info(f"  => Estimated Epochs: {est_epochs:.2f}")

    # =================================================================

    # 配置优化器和调度器 (现在传入的 max_train_steps 是精确计算过的)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model, cfg)

    # 创建训练器实例 — 整合所有组件
    trainer = UAVVLATrainer(
        cfg=cfg,
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    # 训练准备: LoRA 注入 → 模块冻结 → 分布式封装 → WandB 初始化
    trainer.prepare_training()
    # 执行训练循环: 前向 → 反向 → 评估 → 保存检查点
    trainer.train()

    logger.info("Training complete!")

    # 分布式训练清理
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UAV-VLA Training")
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="starVLA/config/training/unified.yaml",
        help="Path to YAML config (recommended: unified.yaml)",
    )
    args, extra_args = parser.parse_known_args()

    from starVLA.config.config_loader import load_config
    overrides = normalize_dotlist_args(extra_args) if extra_args else None
    cfg = load_config(args.config_yaml, overrides=overrides)

    # Debug mode
    if cfg.get("is_debug", False) and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy
        debugpy.listen(("0.0.0.0", 10092))
        print("Waiting for debugger...")
        debugpy.wait_for_client()

    main(cfg)
