# UAV-VLA Training with History Actions - Migration Guide

## Overview

This guide explains how to migrate from the original UAV-VLA training to the new version with history actions support.

## Key Changes

### 1. Data Loading (V1 → V2)

**V1 (Original)**:
```python
from starVLA.dataloader.hf_uav_dataset import HFUAVDataset, HFUAVDatasetConfig

config = HFUAVDatasetConfig(
    data_dir="/path/to/data",
    horizon=10,
    output_mode="PWVA",
)
dataset = HFUAVDataset(config)
```

**V2 (With History Actions)**:
```python
from starVLA.dataloader.hf_uav_dataset_v2 import HFUAVDatasetV2, HFUAVDatasetConfig

config = HFUAVDatasetConfig(
    data_dir="/path/to/data",
    horizon=16,  # Increased from 10 to 16
    history_window=4,  # NEW: Historical action window
    output_mode="PWVA",
    enable_tail_padding=True,  # NEW: Enable padding for tail
    normalize_actions=True,  # NEW: Normalize vel/acc
)

# Compute global statistics (first pass)
dataset = HFUAVDatasetV2(config)
global_stats = dataset.compute_global_statistics(max_samples=10000)

# Update config with stats
config.global_stats = global_stats

# Create final dataset
dataset = HFUAVDatasetV2(config)
```

### 2. Data Format Changes

**V1 Sample**:
```python
{
    'image': [PIL Image],
    'lang': str,
    'state': [1, D],
    'action': [H, D],  # H=10
    'traj_id': str,
    'step_idx': int,
}
```

**V2 Sample**:
```python
{
    'image': [PIL Image],
    'lang': str,
    'state': [1, D],
    'history_actions': [K, D],  # NEW: K=4
    'action': [H, D],  # H=16
    'action_mask': [H],  # NEW: 1=valid, 0=padding
    'traj_id': str,
    'step_idx': int,
}
```

### 3. Model Wrapping

**Wrap existing model with history actions support**:
```python
from starVLA.model.framework.QwenGR00T import Qwen_GR00T
from starVLA.model.adapters.history_actions_adapter import wrap_model_with_history_support

# Create base model
base_model = Qwen_GR00T(config)

# Wrap with history actions support
model = wrap_model_with_history_support(
    model=base_model,
    history_window=4,
    use_history_projection=False,  # Optional: project history to different dim
)
```

### 4. Training Loop Changes

**V1 Training**:
```python
for batch in dataloader:
    loss = model(
        batch_images=[ex['image'] for ex in batch],
        instructions=[ex['lang'] for ex in batch],
        actions=torch.stack([torch.from_numpy(ex['action']) for ex in batch]),
        state=torch.stack([torch.from_numpy(ex['state']) for ex in batch]),
    )
    loss['action_loss'].backward()
```

**V2 Training**:
```python
for batch in dataloader:
    # Extract history actions and masks
    history_actions = torch.stack([torch.from_numpy(ex['history_actions']) for ex in batch])
    action_mask = torch.stack([torch.from_numpy(ex['action_mask']) for ex in batch])

    loss = model(
        batch_images=[ex['image'] for ex in batch],
        instructions=[ex['lang'] for ex in batch],
        actions=torch.stack([torch.from_numpy(ex['action']) for ex in batch]),
        action_mask=action_mask,  # NEW
        state=torch.stack([torch.from_numpy(ex['state']) for ex in batch]),
        history_actions=history_actions,  # NEW
    )

    # Use masked loss (automatically computed by adapter)
    loss['action_loss'].backward()
```

### 5. Inference Changes

**V1 Inference (Stateless)**:
```python
# Each prediction is independent
for t in range(num_steps):
    state = get_current_state()
    image = get_current_image()
    instruction = get_instruction()

    action = model.predict(
        images=[image],
        instructions=[instruction],
        states=state,
    )

    execute_action(action[0, 0])  # Use first predicted action
```

**V2 Inference (Stateful with Temporal Integration)**:
```python
from starVLA.inference.stateful_predictor import StatefulPredictor, TemporalIntegrationConfig

# Create stateful predictor
config = TemporalIntegrationConfig(
    horizon=16,
    history_window=4,
    weight_mode='linear_decay',  # or 'uniform', 'exponential_decay'
)

predictor = StatefulPredictor(
    config=config,
    model=model,
    global_stats=global_stats,
    device='cuda'
)

# Initialize with zero actions
predictor.reset()

# Stateful prediction loop
for t in range(num_steps):
    state = get_current_state()
    image = get_current_image()
    instruction = get_instruction()

    # Predict with temporal integration
    integrated_action, raw_prediction = predictor.predict_and_integrate(
        state=state,
        image=image,
        instruction=instruction,
        return_raw_prediction=True
    )

    # Execute integrated action
    execute_action(integrated_action)

    # Update history buffer
    predictor.update_history(integrated_action)
```

### 6. Checkpoint Saving

**Save global statistics with checkpoint**:
```python
# During training
checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'global_stats': global_stats.to_dict(),  # NEW
    'config': {
        'horizon': 16,
        'history_window': 4,
        'output_mode': 'PWVA',
        # ... other config
    }
}
torch.save(checkpoint, 'checkpoint.pth')

# During inference
checkpoint = torch.load('checkpoint.pth')
global_stats = GlobalNormalizationStats.from_dict(checkpoint['global_stats'])
```

## Configuration File Example

**experiment_matrix_2026/exp_v2_example.yaml**:
```yaml
# Experiment configuration with history actions support

experiment:
  name: "exp_v2_qwen3_2b_pwva_history"
  description: "Qwen3-2B with history actions (K=4, H=16)"

model:
  name: "QwenGR00T"
  qwenvl:
    model_id: "Qwen/Qwen3-VL-2B-Instruct"
  action_model:
    action_model_type: "gr00t"
    hidden_dim: 1536
    action_dim: 12  # PWVA: 3(pos) + 3(att) + 3(vel) + 3(acc)
    action_horizon: 16  # Increased from 10 to 16
    use_proprio: true

  # History actions configuration
  history_window: 4
  use_history_projection: false

data:
  dataset_type: "hf_uav_v2"
  data_root_dir: "/root/shared-nvme/zhangzhibo/uav-flow3"
  per_device_batch_size: 12
  num_workers: 16
  streaming: true

  # Temporal configuration
  horizon: 16
  history_window: 4
  stride: 1

  # Data mode
  input_mode: "PWVA"
  output_mode: "PWVA"
  use_delta_pos: true
  use_delta_att: true

  # Padding and normalization
  enable_tail_padding: true
  normalize_actions: true
  frequency: 20                  # 指定采样频率 (20 或 10)
  norm_method: percentile        # 开启 1%/99% 归一化 (映射到 [-1, 1])
  compute_global_stats: true

trainer:
  max_train_steps: 10000
  num_warmup_steps: 2000
  save_interval: 2000
  eval_interval: 2000

  learning_rate:
    base: 1.5e-04
    qwen_vl_interface: 1e-05
    action_model: 1.5e-04

  gradient_clipping: 0.6
  gradient_accumulation_steps: 2

loss_config:
  # Masked loss automatically applied by adapter
  use_masked_loss: true

  # Other loss weights
  lambda_base: 1.0
  lambda_endpoint: 0.5
  lambda_smoothness: 0.2
  lambda_physics: 0.3

metrics_config:
  primary_metric: "ndtw"
  compute_dtw: true
  compute_ndtw: true
  compute_ate: true
  compute_fde: true
```

## Performance Expectations

### Data Utilization
- **V1**: Discards trajectory tail (< horizon frames)
- **V2**: Uses tail with padding → ~10-15% more training samples

### Trajectory Smoothness
- **V1**: Single-step prediction, no temporal integration
- **V2**: Temporal integration with weighted averaging → Smoother trajectories

### Expected Improvements
- **NDTW**: +5-10% improvement (from temporal integration)
- **ATE**: +10-15% improvement (from smoother trajectories)
- **FDE**: +15-20% improvement (from better long-term prediction)

## Troubleshooting

### Issue: OOM during training
**Solution**: Reduce batch_size or use gradient checkpointing
```python
model.base_model.gradient_checkpointing_enable()
```

### Issue: Global statistics not computed
**Solution**: Compute stats before training
```python
dataset = HFUAVDatasetV2(config)
global_stats = dataset.compute_global_statistics(max_samples=10000)
config.global_stats = global_stats
```

### Issue: Action mask not applied
**Solution**: Ensure adapter is used
```python
model = wrap_model_with_history_support(base_model, history_window=4)
```

### Issue: Temporal integration not working
**Solution**: Check predictor initialization
```python
predictor.reset()  # Initialize history buffer
```

## Migration Checklist

- [ ] Update data loading to V2
- [ ] Compute global normalization statistics
- [ ] Wrap model with history actions adapter
- [ ] Update training loop to use history_actions and action_mask
- [ ] Update inference to use StatefulPredictor
- [ ] Save global_stats in checkpoints
- [ ] Update configuration files (horizon=16, history_window=4)
- [ ] Test on small dataset first
- [ ] Monitor masked loss vs original loss
- [ ] Evaluate temporal integration smoothness

## Next Steps

1. **Test on small dataset**: Verify all components work together
2. **Compare V1 vs V2**: Run both versions on same data
3. **Tune temporal integration**: Experiment with weight_mode
4. **Scale to full dataset**: Train on complete dataset
5. **Evaluate on real UAV**: Test in simulation or real flight
