# Cursor Bug Checklist (2026-03-08)

本清单依据 `cursor_transcripts.md` 中明确提到的 bug/修复项，逐条核验当前代码状态。

## 1. 训练与推理数据链路

- [x] `history_actions` 从 dataloader 传到训练模型（GR00T/OFT）
  - 证据: `starVLA/training/train_uav_vla.py`（`history_actions` 写入 `example`）
  - 证据: `starVLA/model/framework/QwenGR00T.py`（训练/推理均读取并拼接 history）
  - 证据: `starVLA/model/framework/QwenOFT.py`（训练/推理均读取 history，通过 `StateHistoryEncoder` 注入）

- [x] OFT 支持 `action_mask`（尾部 padding 不再污染损失）
  - 证据: `starVLA/model/framework/QwenOFT.py`（`action_mask_cropped` + 加权 L1）

- [x] GR00T/Dual FlowMatching 支持 `action_mask`
  - 证据: `starVLA/model/modules/action_model/GR00T_ActionHeader.py`
  - 证据: `starVLA/model/modules/action_model/DualActionHead.py`

## 2. Eval 对齐与反归一化

- [x] eval 脚本统一使用单一归一化/反归一化工具（不再散落 ActionDenormalizer）
  - 证据: `eval_system/coord_utils.py` (`PercentileNormalizer`, `build_state_vector`, `apply_action`, `make_server_pose`)
  - 证据: `eval_system/run_parallel_eval.py`, `eval_system/run_batch_eval.py`, `eval_system/run_full_eval.py`, `eval_system/run_parallel_eval_save.py`

- [x] eval 推理阶段传入 `state` + `history_actions`
  - 证据: 上述 4 个脚本的 `example` 构造

- [x] eval 启用 chunk 时序集成（ActionChunkEnsembler）
  - 证据: `eval_system/action_ensembler.py`
  - 证据: 上述 4 个脚本均实例化并调用 `add_chunk/get_action/step`

- [x] `run_parallel_eval_save.py` 的 `action_dim` 未定义问题已修复
  - 证据: `eval_system/run_parallel_eval_save.py`（`TaskSlot(..., action_dim=...)` 与构造调用一致）

- [x] Euler 顺序在 eval 链路统一（内部 model 顺序 `[roll, yaw, pitch]`，对 server 转回 `[roll, pitch, yaw]`）
  - 证据: `eval_system/coord_utils.py` (`sim_euler_to_model`, `model_euler_to_sim`, `make_server_pose`)

## 3. Loss 设计与训练落盘

- [x] LossManager 在训练中生效（OFT auxiliary）
  - 证据: `starVLA/training/train_uav_vla.py`（`pred_actions` 分支调用 `self.loss_manager(...)`）

- [x] PWVA 分量索引修正为 `P(0:3), W(3:6), V(6:9), A(9:12)`
  - 证据: `starVLA/losses/loss_manager.py` (`_get_component_indices`)

- [x] PhysicsConsistencyLoss 支持 PWVA 自定义索引
  - 证据: `starVLA/losses/physics_consistency.py` (`component_indices`)
  - 证据: `starVLA/losses/loss_manager.py` 初始化 physics 时传递 `component_indices`

- [x] GR00T FlowMatching 分量权重已接入
  - 证据: `starVLA/model/modules/action_model/GR00T_ActionHeader.py`（`component_weights` + 按分量加权）
  - 证据: `starVLA/model/framework/QwenGR00T.py`（构造并传递 `component_weights`）

- [x] OFT 返回 `pred_actions/actions_target/action_mask_cropped` 用于辅助损失
  - 证据: `starVLA/model/framework/QwenOFT.py`

- [x] loss 细分项与 mask 指标可落盘（jsonl/wandb）
  - 证据: `starVLA/training/train_uav_vla.py`（收集 `*loss*`、`mask_*`、`diag_*`）
  - 证据: GR00T/OFT/DualHead 输出包含 `pw_loss/va_loss/mask_valid_ratio/...`

- [x] 本轮新增：全部关键加权路径按权重和归一化，避免配置切换时标尺漂移
  - 证据: `starVLA/losses/loss_manager.py`（`normalize_total_by_lambda_sum`, `normalize_dual_head_by_weight_sum`）
  - 证据: `starVLA/losses/physics_consistency.py`（按 `weight_sum` 与坐标维归一化）
  - 证据: `starVLA/model/modules/action_model/GR00T_ActionHeader.py`（按 `dim_weight_sum` 归一化）
  - 证据: `starVLA/model/modules/action_model/DualActionHead.py`（分量归一化 + dual 归一化）
  - 证据: `starVLA/model/framework/QwenOFT.py`（加权 L1 归一化 + dual 归一化）
  - 证据: `starVLA/training/train_uav_vla.py`（`main+aux` 按 `(1+lambda_aux)` 归一化）

## 4. 相机位姿/0205_fix

- [x] `0205_fix` 相机位姿变换参数化并统一
  - 证据: `eval_system/camera_pose.py`（`DATA_PRESETS`: `original/0205_fix/isaacsim_native`）

- [x] server 与 collector 统一使用 camera_pose 逻辑
  - 证据: `datacollect0204/batch_collector_v6.py`
  - 证据: `eval_system/datacollect/batch_collector_v6.py`
  - 证据: `eval_system/server/unified_sim_server*.py`

## 5. 残余问题（非阻断）

- [ ] 旧实验 YAML 中仍保留历史冗余键（如 `loss.use_delta`, `loss_config.use_masked_loss`）
  - 说明: 统一入口 `unified.yaml + config_loader.py` 路径不依赖这些键；但旧文件未完全清理。

- [ ] `run_parallel_eval_save.py` 存在大量注释掉旧代码（可读性较差）
  - 说明: 当前活跃代码可运行，但建议后续做一次“删除注释历史块”的清理。

## 6. 本次核验执行

- 语法检查通过:
  - `python3 -m py_compile` 对 loss/框架/训练/eval/server/collector 相关文件全部通过。

- loss 标尺一致性回归通过:
  - `LossManager` 在 lambda 整体缩放下 `total_loss` 不变。
  - dual-head 在 `(pw,va)` 权重同比例缩放下 `total_loss` 不变。
  - `PhysicsConsistencyLoss` 在内部权重同比例缩放下 `total_loss` 不变。
