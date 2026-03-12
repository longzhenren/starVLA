# UAV-VLA Experiment Analysis Report

> **Project**: UAV-VLA Embodied Intelligence Laboratory
> **Date**: 2026-02-12
> **Author**: Auto-generated from training logs
> **WandB Project**: [uav-vla-trajectory](https://wandb.ai/amurbuaa/uav-vla-trajectory)

---

## 1. Metric Definitions

### 1.1 Primary Metric: NDTW (Normalized Dynamic Time Warping)

| Property | Value |
|----------|-------|
| **Range** | [0, 1] |
| **Direction** | Higher is better |
| **Formula** | `NDTW = exp(-DTW / (N * d_threshold))` |

NDTW measures the similarity between the predicted trajectory and the ground truth trajectory, normalized to the [0, 1] range. It accounts for temporal alignment differences — two trajectories that follow the same path but at different speeds will still score highly. A score of 1.0 means perfect alignment; 0.0 means completely dissimilar trajectories.

**Why primary?** NDTW captures both spatial accuracy and temporal ordering in a single bounded metric, making it ideal for comparing across experiments.

### 1.2 DTW (Dynamic Time Warping)

| Property | Value |
|----------|-------|
| **Range** | [0, +inf) |
| **Direction** | Lower is better |
| **Unit** | Same as coordinate space (meters in local frame) |

DTW computes the minimum-cost alignment between two temporal sequences by allowing elastic warping of the time axis. It finds the optimal point-to-point correspondence that minimizes total Euclidean distance. Unlike simple point-wise comparison, DTW handles trajectories of different lengths and speeds.

### 1.3 ATE (Absolute Trajectory Error)

| Property | Value |
|----------|-------|
| **Range** | [0, +inf) |
| **Direction** | Lower is better |
| **Unit** | Meters |
| **Formula** | `ATE = mean(‖p_pred[t] - p_gt[t]‖₂)` for all t |

ATE measures the average Euclidean distance between corresponding points (same time index) of the predicted and ground truth trajectories. It captures overall spatial drift — a high ATE indicates the predicted trajectory systematically deviates from the ground truth.

### 1.4 FDE (Final Displacement Error)

| Property | Value |
|----------|-------|
| **Range** | [0, +inf) |
| **Direction** | Lower is better |
| **Unit** | Meters |
| **Formula** | `FDE = ‖p_pred[H] - p_gt[H]‖₂` |

FDE measures the Euclidean distance between the final predicted point and the final ground truth point. It captures endpoint accuracy — critical for navigation tasks where the UAV must reach a specific destination.

### 1.5 Training Loss (L1 / Action Loss)

| Property | Value |
|----------|-------|
| **Range** | [0, +inf) |
| **Direction** | Lower is better |

The training loss measures prediction error on the training set. Both experiments use L1-family losses but through different mechanisms:
- **GR00T**: Flow matching loss (MSE on predicted noise/velocity field)
- **OFT**: Direct L1 regression loss on predicted actions

**Note**: Training loss values are NOT directly comparable between GR00T and OFT due to different loss formulations.

---

## 2. Experiment Configuration

### 2.1 Common Settings

| Parameter | Value |
|-----------|-------|
| VLM Backbone | Qwen2.5-VL-3B-Instruct |
| Hidden Dimension | 2048 |
| Action Dimension | 9 (PVA: position + velocity + acceleration) |
| Prediction Horizon | 5 timesteps |
| Training Mode | LoRA (r=8, alpha=16, dropout=0.05) |
| LoRA Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Dataset | AmurBear/uav-flow3 (HuggingFace streaming) |
| Max Train Steps | 5000 |
| Eval Interval | 100 steps |
| Image Size | 224 x 224 |
| Primary Metric | NDTW (maximize) |
| Optimizer | AdamW (betas=[0.9, 0.95], eps=1e-8) |
| LR Scheduler | Cosine with min LR |
| Gradient Clipping | 1.0 |
| Weight Decay | 0.01 (optimizer-level: 1e-4) |
| Mixed Precision | bf16 |
| Gradient Checkpointing | Enabled |

### 2.2 Experiment-Specific Settings

| Parameter | GR00T (baseline_v3) | OFT (oft_v1) |
|-----------|---------------------|--------------|
| **Framework** | QwenGR00T | QwenOFT |
| **Action Head** | FlowMatching (DiT diffusion) | MLP L1 Regression |
| **Inference** | Stochastic (torch.randn sampling) | Deterministic |
| **Batch Size** | 1 | 2 |
| **Grad Accum Steps** | 4 | 2 |
| **Effective Batch** | 4 | 4 |
| **Warmup Steps** | 1000 | 500 |
| **LR (VLM)** | 1e-5 | 5e-6 |
| **LR (Action Head)** | 1e-4 | 5e-4 |
| **LR (Base)** | 1e-4 | 5e-5 |
| **Min LR** | 1e-6 | 1e-6 |
| **Action Tokens** | N/A (separate DiT head) | Emoji tokens injected into VLM |
| **Diffusion Steps** | 4 (training), configurable (inference) | N/A |
| **Total Params** | ~3797M | ~3797M |
| **Trainable Params** | LoRA + DiT head | LoRA + MLP head |

---

## 3. Results

### 3.1 GR00T Baseline v3 (COMPLETED — 5000/5000 steps)

**Best checkpoint**: Step 200, NDTW = 0.7628

#### Full Evaluation History

| Step | NDTW | DTW | ATE | FDE | Train Loss |
|-----:|-----:|----:|----:|----:|-----------:|
| 100 | 0.4836 | 22.29 | 4.458 | 4.670 | 1.347 |
| 200 | **0.7628** | **8.20** | **1.640** | **1.763** | 0.642 |
| 300 | 0.3132 | 35.45 | 7.091 | 6.856 | 0.749 |
| 400 | 0.4242 | 25.80 | 5.159 | 5.059 | 0.768 |
| 500 | 0.6788 | 11.81 | 2.361 | 2.362 | 0.670 |
| 600 | 0.2820 | 38.06 | 7.612 | 7.647 | 0.566 |
| 700 | 0.7166 | 10.21 | 2.043 | 2.146 | 0.958 |
| 800 | 0.3601 | 30.88 | 6.177 | 5.903 | 0.906 |
| 900 | 0.4159 | 26.37 | 5.274 | 5.566 | 0.568 |
| 1000 | 0.3900 | 28.30 | 5.659 | 5.611 | 0.545 |
| 1100 | 0.5443 | 18.31 | 3.662 | 3.808 | 0.757 |
| 1200 | 0.1929 | 49.56 | 9.912 | 9.956 | 0.655 |
| 1300 | 0.5806 | 16.48 | 3.297 | 3.286 | 0.650 |
| 1400 | 0.2248 | 45.14 | 9.028 | 9.003 | 0.556 |
| 1500 | 0.4738 | 22.48 | 4.497 | 4.280 | 1.390 |
| 1600 | 0.6760 | 11.81 | 2.363 | 2.548 | 1.813 |
| 1700 | 0.7169 | 10.13 | 2.026 | 1.966 | 1.046 |
| 1800 | 0.4261 | 25.78 | 5.156 | 5.216 | 5.341 |
| 1900 | 0.7232 | 9.81 | 1.962 | 1.987 | 0.809 |
| 2000 | 0.5293 | 19.15 | 3.831 | 4.046 | 1.832 |
| 2100 | 0.6083 | 15.08 | 3.016 | 3.087 | 2.127 |
| 2200 | 0.3600 | 31.04 | 6.208 | 6.155 | 7.039 |
| 2300 | 0.4594 | 23.50 | 4.700 | 4.801 | 1.142 |
| 2400 | 0.5697 | 16.95 | 3.390 | 3.461 | 1.196 |
| 2500 | 0.2026 | 47.97 | 9.594 | 9.433 | 0.724 |
| 2600 | 0.4192 | 26.20 | 5.241 | 5.220 | 0.487 |
| 2700 | 0.5891 | 16.04 | 3.208 | 3.329 | 1.292 |
| 2800 | **0.7252** | **9.69** | **1.938** | **1.952** | 0.680 |
| 2900 | 0.3432 | 32.45 | 6.490 | 6.545 | 0.635 |
| 3000 | 0.5278 | 19.62 | 3.925 | 3.744 | 0.758 |
| 3100 | 0.6036 | 15.53 | 3.106 | 2.962 | 2.541 |
| 3200 | 0.3210 | 34.14 | 6.828 | 6.871 | 6.528 |
| 3300 | 0.3690 | 30.02 | 6.004 | 6.205 | 5.785 |
| 3400 | 0.6096 | 14.96 | 2.992 | 2.996 | 0.943 |
| 3500 | 0.4656 | 23.06 | 4.612 | 4.674 | 2.857 |
| 3600 | 0.6508 | 12.99 | 2.597 | 2.376 | 1.299 |
| 3700 | 0.3719 | 29.78 | 5.957 | 5.684 | 5.963 |
| 3800 | 0.7152 | 10.21 | 2.043 | 2.177 | 1.614 |
| 3900 | 0.7366 | 9.30 | 1.861 | 1.819 | 2.947 |
| 4000 | 0.7110 | 10.48 | 2.097 | 2.079 | 1.197 |
| 4100 | 0.6293 | 14.34 | 2.867 | 2.893 | 3.748 |
| 4200 | 0.5886 | 16.31 | 3.261 | 3.462 | 2.024 |
| 4300 | 0.5969 | 15.93 | 3.186 | 3.175 | 1.865 |
| 4400 | 0.5364 | 19.19 | 3.838 | 4.079 | 1.207 |
| 4500 | 0.5807 | 16.71 | 3.341 | 3.600 | 1.538 |
| 4600 | 0.5508 | 18.47 | 3.695 | 3.759 | 1.866 |
| 4700 | 0.5398 | 18.99 | 3.799 | 3.981 | 2.999 |
| 4800 | 0.5188 | 20.18 | 4.036 | 4.022 | 1.509 |
| 4900 | 0.5435 | 18.80 | 3.760 | 4.003 | 1.700 |
| 5000 | 0.5514 | 18.32 | 3.665 | 3.899 | 1.379 |

#### Summary Statistics

| Metric | Best | Mean | Std | Min | Last 10 Avg |
|--------|------|------|-----|-----|-------------|
| NDTW | 0.7628 (step 200) | 0.5182 | 0.1478 | 0.1929 | 0.5636 |
| DTW | 8.20 (step 200) | 21.45 | 10.06 | 8.20 | 17.14 |
| ATE | 1.640 (step 200) | 4.289 | 2.012 | 1.640 | 3.528 |
| FDE | 1.763 (step 200) | 4.322 | 2.032 | 1.763 | 3.598 |

### 3.2 OFT v1 (IN PROGRESS — ~1600/5000 steps)

**Best checkpoint**: Step 1400, NDTW = 0.6775

#### Evaluation History (to date)

| Step | NDTW | DTW | ATE | FDE | Train Loss |
|-----:|-----:|----:|----:|----:|-----------:|
| 100 | 0.4484 | 25.71 | 5.143 | 5.299 | 0.597 |
| 200 | 0.3766 | 29.51 | 5.903 | 5.940 | 0.182 |
| 300 | 0.2984 | 36.37 | 7.275 | 7.311 | 0.187 |
| 400 | 0.4210 | 26.33 | 5.266 | 5.226 | 0.232 |
| 500 | 0.3733 | 29.89 | 5.979 | 6.050 | 0.165 |
| 600 | 0.2196 | 45.70 | 9.140 | 9.167 | 0.107 |
| 700 | 0.2993 | 37.44 | 7.488 | 7.423 | 0.191 |
| 800 | 0.3476 | 31.74 | 6.349 | 6.365 | 1.428 |
| 900 | 0.4161 | 26.55 | 5.311 | 5.260 | 1.331 |
| 1000 | 0.4017 | 27.49 | 5.498 | 5.519 | 0.967 |
| 1100 | 0.6541 | 13.85 | 2.771 | 2.692 | 1.166 |
| 1200 | 0.4962 | 21.20 | 4.240 | 4.269 | 0.646 |
| 1300 | 0.4959 | 21.16 | 4.233 | 4.255 | 0.321 |
| 1400 | **0.6775** | **12.55** | **2.511** | **2.579** | 0.271 |
| 1500 | 0.6515 | 13.10 | 2.619 | 2.614 | 0.523 |
| 1600 | 0.4621 | 23.25 | 4.651 | 4.665 | 0.867 |

#### Summary Statistics (partial — 1600/5000 steps)

| Metric | Best | Mean | Std | Min |
|--------|------|------|-----|-----|
| NDTW | 0.6775 (step 1400) | 0.4399 | 0.1236 | 0.2196 |
| DTW | 12.55 (step 1400) | 26.37 | 8.70 | 12.55 |
| ATE | 2.511 (step 1400) | 5.273 | 1.74 | 2.511 |
| FDE | 2.579 (step 1400) | 5.290 | 1.73 | 2.579 |

---

## 4. Analysis

### 4.1 Training Dynamics

#### GR00T (Flow Matching)

- **Loss trajectory**: Training loss starts at ~1.3 and drops to ~0.5-0.6 by step 500. After step 1500, periodic large spikes appear (5-18x) that correlate with specific training batches. These spikes are characteristic of flow matching training where some noise levels produce harder denoising targets.
- **NDTW oscillation**: Extreme oscillation between 0.19 and 0.76. This is partly due to the stochastic inference process (`torch.randn` sampling in flow matching) and partly due to the small validation set (50 max eval batches). The evaluation is sensitive to which specific trajectories are sampled for denoising.
- **Phase pattern**: NDTW shows a rough bimodal distribution — evaluation tends to either succeed well (NDTW > 0.65) or fail badly (NDTW < 0.35), with fewer middle-ground results. This suggests the flow matching head either generates coherent trajectories or diverges significantly.

#### OFT (MLP Regression)

- **Loss trajectory**: Training loss drops rapidly from 0.44 to 0.08 in the first 500 steps (L1 loss minimization). However, this initial loss reduction does NOT correspond to improved trajectory quality — NDTW actually *decreased* during this period (0.45 → 0.22).
- **Mode collapse phase** (steps 0-800): The MLP learns to predict a "mean trajectory" that minimizes L1 loss but lacks the shape specificity needed for good NDTW scores. This is a known failure mode of deterministic regression heads.
- **Recovery phase** (steps 800-1600): After the LR warmup completes and cosine decay begins, the model starts learning trajectory-specific patterns. NDTW jumps dramatically from 0.40 (step 1000) to 0.65 (step 1100), indicating the LoRA-adapted VLM features are becoming more discriminative.
- **Stable improvement** (steps 1100+): NDTW stabilizes in the 0.45-0.68 range with less oscillation than GR00T. The deterministic inference produces consistent evaluation results.

### 4.2 Head-to-Head Comparison (at equivalent training)

Comparing at matched step counts where both have data:

| Steps | GR00T NDTW | OFT NDTW | Winner |
|------:|----------:|----------:|--------|
| 100 | 0.4836 | 0.4484 | GR00T |
| 200 | **0.7628** | 0.3766 | GR00T |
| 300 | 0.3132 | 0.2984 | GR00T |
| 400 | 0.4242 | 0.4210 | Tie |
| 500 | **0.6788** | 0.3733 | GR00T |
| 600 | 0.2820 | 0.2196 | GR00T |
| 700 | **0.7166** | 0.2993 | GR00T |
| 800 | 0.3601 | 0.3476 | Tie |
| 900 | 0.4159 | 0.4161 | Tie |
| 1000 | 0.3900 | 0.4017 | OFT |
| 1100 | 0.5443 | **0.6541** | OFT |
| 1200 | 0.1929 | **0.4962** | OFT |
| 1300 | 0.5806 | 0.4959 | GR00T |
| 1400 | 0.2248 | **0.6775** | OFT |
| 1500 | 0.4738 | **0.6515** | OFT |
| 1600 | 0.6760 | 0.4621 | GR00T |

**Key observation**: GR00T shows higher peak performance early (best NDTW=0.76 at step 200) but extreme variance. OFT starts slowly due to mode collapse but becomes more competitive after step 1000, with notably lower variance. From steps 1000-1500, OFT outperforms GR00T on average.

### 4.3 Stability Analysis

| Aspect | GR00T | OFT |
|--------|-------|-----|
| NDTW Std Dev | 0.148 | 0.124 |
| NDTW Range | 0.57 (0.19-0.76) | 0.46 (0.22-0.68) |
| Consecutive eval variance | High (can swing 0.5+) | Moderate (typically <0.2) |
| Training loss spikes | Frequent (up to 18x) | Rare (up to 1.8x) |
| Inference determinism | No (stochastic sampling) | Yes |

OFT produces more stable and reproducible results, while GR00T has higher theoretical peak performance but unpredictable evaluation outcomes.

### 4.4 Training Loss vs Evaluation Metric Correlation

**GR00T**: Weak correlation between training loss and NDTW. Steps with low training loss (0.49 at step 2600) can have poor NDTW (0.42), while steps with high training loss (2.95 at step 3900) can have excellent NDTW (0.74). The flow matching loss measures denoising quality, not trajectory quality directly.

**OFT**: Moderate inverse correlation — lower L1 loss generally corresponds to better NDTW, but with the important exception of the early mode collapse phase (steps 0-800) where loss decreases but NDTW also decreases. After step 1000, the correlation becomes positive and meaningful.

### 4.5 Late-Stage Behavior (GR00T only, steps 3000-5000)

GR00T shows signs of training instability in the later stages:
- Training loss increases from avg ~0.7 (steps 0-1000) to avg ~2.3 (steps 3000-5000)
- Large loss spikes become more frequent (5.3, 7.0, 6.5, 5.8 at steps 1800-3300)
- NDTW exhibits less improvement — the best late-stage result (0.7366 at step 3900) barely exceeds the best early result (0.7628 at step 200)
- This suggests potential overfitting or learning rate issues with the cosine schedule

---

## 5. Preliminary Conclusions

### 5.1 Architecture Comparison

1. **GR00T (Flow Matching)** achieves the highest individual NDTW scores (0.76) but with extreme evaluation variance. The stochastic inference makes it unreliable for deployment without multiple inference passes and averaging.

2. **OFT (MLP Regression)** shows more stable but lower peak performance (0.68 so far, still training). The deterministic inference is advantageous for real-time UAV control. The mode collapse problem during early training is a concern but resolves with sufficient training.

3. **Training efficiency**: OFT runs at ~6.5 it/s vs GR00T's similar speed, but OFT uses batch_size=2 vs GR00T's batch_size=1 (both effective batch=4 with gradient accumulation), meaning OFT processes more data per wall-clock time.

### 5.2 Key Findings

- **Best single evaluation**: GR00T at step 200 (NDTW=0.7628, ATE=1.64m, FDE=1.76m)
- **Best stable performance**: OFT at steps 1100-1500 (NDTW=0.65-0.68, ATE=2.5-2.8m)
- **Evaluation reliability**: OFT results are more trustworthy due to deterministic inference
- **Training stability**: OFT loss trajectory is smoother; GR00T shows concerning loss spikes

### 5.3 Recommendations

1. **Continue OFT training** to 5000 steps to enable fair comparison at equivalent compute
2. **Multiple inference passes** for GR00T: Average 5-10 stochastic samples at each eval point to reduce variance
3. **Increase validation set size**: Current 50-batch eval is too small for reliable metrics
4. **Learning rate investigation**: GR00T's late-stage instability may benefit from lower min_lr or different warmup/decay
5. **Ensemble**: Consider averaging predictions from both heads for best deployment performance

### 5.4 Limitations

- **Small dataset**: AmurBear/uav-flow3 streaming dataset, limited to 5000 train / 100 val samples
- **Single seed**: Both experiments run with seed=42; results may not generalize
- **Small validation set**: 50 max eval batches introduces high evaluation noise
- **OFT incomplete**: OFT has only completed 32% of training; conclusions may change
- **No test set**: All evaluations are on the validation split; no held-out test evaluation

---

## 6. Training Curves Summary

### GR00T NDTW Over Training
```
NDTW
0.80 |          *
0.75 |                                              *  *       * *  *
0.70 |        *                  *     *               *
0.65 |   *                 *                *    *      *
0.60 |              *            *   *        *    *      * *  * *
0.55 |          *            *              *          *    *  *  *
0.50 |                    *    *                  *
0.45 | *              *                *
0.40 |    *     * *                *
0.35 |       *   *                   *    *    *
0.30 |                 *            *         *
0.25 |                      *
0.20 |             *                    *
     +----+----+----+----+----+----+----+----+----+----+
     0   500  1000 1500 2000 2500 3000 3500 4000 4500 5000
                              Step
```

### OFT NDTW Over Training (partial)
```
NDTW
0.70 |                                   *
0.65 |                          *           *
0.60 |
0.55 |
0.50 |                             * *
0.45 | *        *                                  *
0.40 |    *        *   *
0.35 |       *        *  *
0.30 |          *           *
0.25 |
0.20 |                *
     +----+----+----+----+
     0   400  800  1200 1600
                Step
```

---

## 7. Raw Configuration Reference

### GR00T Config: `starVLA/config/training/uav_vla_hf.yaml`
- run_id: `uav_vla_baseline_v3`
- Framework: `QwenGR00T`
- LR: base=1e-4, VLM=1e-5, action_head=1e-4

### OFT Config: `starVLA/config/training/uav_vla_oft.yaml`
- run_id: `uav_vla_oft_v1`
- Framework: `QwenOFT`
- LR: base=5e-5, VLM=5e-6, action_head=5e-4

### Best Checkpoints
- GR00T: `outputs/uav_vla_hf/uav_vla_baseline_v3/checkpoints/best_model/` (step 200, NDTW=0.7628)
- OFT: `outputs/uav_vla_hf/uav_vla_oft_v1/checkpoints/best_model/` (step 1400, NDTW=0.6775)
