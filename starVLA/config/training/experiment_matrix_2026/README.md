# 实验矩阵配置文件 (2026-02-18)

本目录包含24个实验配置文件，用于系统性评估UAV-VLA模型的不同组合。

## 实验维度

1. **VLM模型** (3种):
   - Qwen3-VL-2B-Instruct (1536 hidden_dim)
   - Qwen3-VL-4B-Instruct (2048 hidden_dim)
   - Qwen2.5-VL-3B-Instruct (2048 hidden_dim)

2. **Depth-Expert** (2种):
   - 使用 Depth-Expert (VQ-VAE + Depth-Expert)
   - 不使用 Depth-Expert (仅RGB)

3. **动作头** (2种):
   - GR00T (FlowMatching)
   - OFT (MLP)

4. **动作模式** (2种):
   - PW (6D): [Δx, Δy, Δz, Δroll, Δpitch, Δyaw]
   - PWVA (12D): [Δx, Δy, Δz, Δroll, Δpitch, Δyaw, vx, vy, vz, ax, ay, az]

## 实验列表

### Qwen3-VL-2B-Instruct (exp001-008)
- exp001: (已重定义) Qwen3-4B + Depth + GR00T + PWVA + PromptInjection (基于 exp009)
- exp002: Qwen3-2B + Depth + GR00T + PW (Priority 3)
- exp003: Qwen3-2B + Depth + OFT + PWVA (Priority 2) ⭐⭐
- exp004: Qwen3-2B + Depth + OFT + PW (Priority 3)
- exp005: Qwen3-2B + NoDepth + GR00T + PWVA (Priority 2) ⭐⭐
- exp006: Qwen3-2B + NoDepth + GR00T + PW (Priority 3)
- exp007: Qwen3-2B + NoDepth + OFT + PWVA (Priority 3)
- exp008: Qwen3-2B + NoDepth + OFT + PW (Priority 3)

### Qwen3-VL-4B-Instruct (exp009-016)
- exp009: Qwen3-4B + Depth + GR00T + PWVA (Priority 1) ⭐⭐⭐
- exp010: Qwen3-4B + Depth + GR00T + PW (Priority 3)
- exp011: Qwen3-4B + Depth + OFT + PWVA (Priority 2) ⭐⭐
- exp012: Qwen3-4B + Depth + OFT + PW (Priority 3)
- exp013: Qwen3-4B + NoDepth + GR00T + PWVA (Priority 2) ⭐⭐
- exp014: Qwen3-4B + NoDepth + GR00T + PW (Priority 3)
- exp015: Qwen3-4B + NoDepth + OFT + PWVA (Priority 3)
- exp016: Qwen3-4B + NoDepth + OFT + PW (Priority 3)

### Qwen2.5-VL-3B-Instruct (exp017-024)
- exp017: Qwen2.5-3B + Depth + GR00T + PWVA (Priority 1) ⭐⭐⭐
- exp018: Qwen2.5-3B + Depth + GR00T + PW (Priority 2) ⭐⭐
- exp019: Qwen2.5-3B + Depth + OFT + PWVA (Priority 2) ⭐⭐
- exp020: Qwen2.5-3B + Depth + OFT + PW (Priority 3)
- exp021: Qwen2.5-3B + NoDepth + GR00T + PWVA (Priority 2) ⭐⭐
- exp022: Qwen2.5-3B + NoDepth + GR00T + PW (Priority 1) ⭐⭐⭐
- exp023: Qwen2.5-3B + NoDepth + OFT + PWVA (Priority 3)
- exp024: Qwen2.5-3B + NoDepth + OFT + PW (Priority 3)

## 优先级说明

- **Priority 1** (⭐⭐⭐): 关键基线实验，最先执行
- **Priority 2** (⭐⭐): 重要对比实验
- **Priority 3**: 全面覆盖实验

## 使用方法

```bash
# 单个实验
python -m starVLA.training.train_uav_vla_hydra \
    --config-path config/training/experiment_matrix_2026 \
    --config-name exp001

# 批量执行（按优先级）
bash scripts/run_experiment_matrix.sh
```

## 预期结果

| 维度 | 配置 | 预期NDTW | 说明 |
|------|------|----------|------|
| VLM规模 | Qwen3-2B | 0.70-0.75 | 轻量级，推理快 |
| VLM规模 | Qwen2.5-3B | 0.73-0.78 | 当前基线 |
| VLM规模 | Qwen3-4B | 0.76-0.82 | 大模型，性能最佳 |
| Depth | 使用 | +2-3% | 空间感知更强 |
| Depth | 不使用 | 基线 | 仅RGB |
| 动作头 | GR00T | 0.75-0.80 | 生成式，多模态 |
| 动作头 | OFT | 0.73-0.78 | 确定性，快速 |
| 动作模式 | PWVA | 0.75-0.80 | 完整动力学 |
| 动作模式 | PW | 0.72-0.77 | 简化模式 |
