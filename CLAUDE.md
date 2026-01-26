# CLAUDE.md - UAV-VLA Project Analysis & Implementation Log

> **Project**: UAV-VLA Embodied Intelligence Laboratory
> **Role**: Chief Algorithm Architect (Embodied AI + UAV)
> **Last Updated**: 2026-01-22

---

## Project Map

### Directory Structure
```
starVLA/
├── starVLA/
│   ├── config/                    # Hydra/YAML configurations
│   │   ├── training/              # Training configs (starvla_cotrain_*.yaml)
│   │   └── deepseeds/             # DeepSpeed configs (zero2/zero3)
│   ├── dataloader/
│   │   ├── lerobot_datasets.py    # Main dataset entry (get_vla_dataset)
│   │   ├── vlm_datasets.py        # VLM dataset for co-training
│   │   └── gr00t_lerobot/
│   │       ├── datasets.py        # LeRobotSingleDataset, LeRobotMixtureDataset
│   │       ├── transform/
│   │       │   ├── state_action.py  # Normalizer, RotationTransform, StateActionTransform
│   │       │   ├── video.py         # VideoTransform, VideoToPIL
│   │       │   └── concat.py        # ConcatTransform
│   │       ├── data_config.py     # ROBOT_TYPE_CONFIG_MAP
│   │       └── schema.py          # DatasetMetadata, ModalityConfig
│   ├── model/
│   │   ├── framework/
│   │   │   ├── QwenGR00T.py       # Qwen + Flow-matching (target: qwen3-gr00t)
│   │   │   ├── QwenOFT.py         # Qwen + Action Token + MLP (target: qwen3-oft)
│   │   │   ├── base_framework.py  # Base class
│   │   │   └── __init__.py        # build_framework() registry
│   │   └── modules/
│   │       ├── vlm/               # Vision-Language Models (QWen2_5, QWen3, Florence2)
│   │       ├── action_model/
│   │       │   ├── GR00T_ActionHeader.py   # FlowmatchingActionHead
│   │       │   ├── MLP_ActionHeader.py     # MLP action head for OFT
│   │       │   └── DiT_modules/            # Diffusion Transformer modules
│   │       └── projector/         # QFormer
│   └── training/
│       ├── train_starvla.py       # Main training entry (VLATrainer)
│       ├── train_starvla_cotrain.py
│       └── trainer_utils/
│           ├── trainer_tools.py   # TrainerUtils, build_param_lr_groups
│           └── config_tracker.py  # AccessTrackedConfig
├── data -> /home/user/uav-data/sim_collected_6env_20260122_final  # Symlink to UAV data
├── examples/                      # Task-specific examples (LIBERO, SimplerEnv, etc.)
└── deployment/                    # Model serving
```

### Key Entry Points
| Component | File | Function/Class |
|-----------|------|----------------|
| Training | `starVLA/training/train_starvla.py` | `main()`, `VLATrainer` |
| Model Build | `starVLA/model/framework/__init__.py` | `build_framework()` |
| Dataset | `starVLA/dataloader/lerobot_datasets.py` | `get_vla_dataset()` |
| GR00T Framework | `starVLA/model/framework/QwenGR00T.py` | `Qwen_GR00T` |
| OFT Framework | `starVLA/model/framework/QwenOFT.py` | `Qwenvl_OFT` |

---

## Data Contract

### UAV Trajectory CSV Format (data/{traj_id}/data.csv)
| Column | Type | Description | Frame |
|--------|------|-------------|-------|
| `step_idx` | int | Time step index | - |
| `sim_time` | float | Simulation timestamp (seconds) | - |
| `image_path` | str | Path to camera image | - |
| **Command (Action)** ||||
| `cmd_x, cmd_y, cmd_z` | float | Target position | Global |
| `cmd_roll, cmd_pitch, cmd_yaw` | float | Target attitude (rad) | Global |
| `cmd_roll_rate, cmd_pitch_rate, cmd_yaw_rate` | float | Target angular velocity | Body |
| `cmd_vx, cmd_vy, cmd_vz` | float | Target linear velocity | Global |
| `cmd_ax, cmd_ay, cmd_az` | float | Target linear acceleration | Global |
| **Observation (State)** ||||
| `obs_pos_x, obs_pos_y, obs_pos_z` | float | Current position | Global |
| `obs_att_w, obs_att_x, obs_att_y, obs_att_z` | float | Current attitude (quaternion) | Global |
| `obs_linvel_x, obs_linvel_y, obs_linvel_z` | float | Current linear velocity | Global |
| `obs_angvel_x, obs_angvel_y, obs_angvel_z` | float | Current angular velocity | Body |
| `obs_linacc_x, obs_linacc_y, obs_linacc_z` | float | Current linear acceleration | Body |
| `obs_roll, obs_pitch, obs_yaw` | float | Current Euler angles (rad) | Global |

### Trajectory Metadata (data/{traj_id}/metadata.json)
```json
{
  "traj_name": "2025-03-14_14-46-22_log",
  "traj_json": "/path/to/original/json",
  "uav_id": 0,
  "scale": 0.01,
  "time_scale": 1.0,
  "position_offset": [x, y, z],
  "isaac_start_pos": [x, y, z],
  "json_start_pos": [x, y, z],
  "trajectory_duration": 9.8,
  "camera": {"resolution": [1280, 720], "fov": 90.0, ...}
}
```

### Trajectory JSON (data/{traj_id}/{traj_id}.json)
```json
{
  "id": "2025-03-14_14-46-22",
  "raw_logs": [[x, y, z, roll, pitch, yaw], ...]
}
```

**CRITICAL FINDING**: JSON files DO contain `instruction` and `instruction_unified` fields.
**Example**: `"instruction": "Move to the tree on the front side"`

### Data Usage Constraint
**IMPORTANT**: Only use `obs_*` columns from CSV. Do NOT use `cmd_*` columns.
- **State**: Current observation (obs_pos_*, obs_linvel_*, obs_linacc_*, etc.)
- **Action**: Future observation trajectory (next H timesteps of obs_* data)

### State/Action Shape Definition (Target)
| Mode | State Shape | Action Shape | Description |
|------|-------------|--------------|-------------|
| P | [B, H, 3] | [B, H, 3] | Position only |
| PV | [B, H, 6] | [B, H, 6] | Position + Velocity |
| PVA | [B, H, 9] | [B, H, 9] | Position + Velocity + Acceleration |
| PVA+Yaw | [B, H, 10] | [B, H, 10] | PVA + Relative Heading |

**Horizon**: H = 10 (default), configurable
**dt**: 0.055s (~18Hz) based on sim_time delta, target 5Hz = 0.2s

---

## Vision Pipeline

### Current Image Loading Path
1. **CSV Column**: `image_path` (currently empty in sample data!)
2. **Video Loading**: `gr00t_lerobot/video.py` → `get_frames_by_timestamps()` / `get_all_frames()`
3. **Transform Chain**: `VideoTransform` → `VideoToPIL` → PIL Image
4. **VLM Input**: `qwen_vl_interface.build_qwenvl_inputs(images, instructions)`

### Image Processing Functions
```python
# starVLA/dataloader/vlm_datasets.py
def process_image_unified(self, image_file):
    image = Image.open(image_file).convert("RGB")
    return image

# starVLA/dataloader/gr00t_lerobot/transform/video.py
class VideoToPIL(VideoTransform):
    # Converts tensor to PIL Image
```

### VLA Model Input Format
```python
# QwenGR00T.forward()
batch_images = [example["image"] for example in examples]  # [B, [PIL_Images]]
instructions = [example["lang"] for example in examples]   # [B, str]
actions = [example["action"] for example in examples]      # [B, T, action_dim]
state = [example["state"] for example in examples]         # [B, 1, state_dim] (optional)
```

---

## StateManager (TO BE IMPLEMENTED)

**Current Status**: No StateManager exists in the project. Must create.

### Proposed Design
```python
class StateManager:
    """Manages P/V/A state composition and local frame transformation."""

    SUPPORTED_MODES = ['P', 'V', 'A', 'PV', 'VA', 'PVA']

    def __init__(self, input_mode: str, output_mode: str, dt: float = 0.2):
        self.input_mode = input_mode
        self.output_mode = output_mode
        self.dt = dt

    def to_local_frame(self, trajectory_df, origin_idx=0):
        """Convert global GPS/world coords to local Cartesian frame."""
        pass

    def compose_state(self, obs_data: dict) -> np.ndarray:
        """Compose state vector from observation columns."""
        pass

    def compose_action(self, cmd_data: dict) -> np.ndarray:
        """Compose action vector from command columns."""
        pass
```

### Local Frame Transformation
1. **Position**: `p_local = p_global - p_origin`
2. **Velocity**: Already in global frame, transform with rotation matrix
3. **Acceleration**: Transform with rotation matrix
4. **Heading**: `yaw_relative = yaw - yaw_origin` (wrapped to [-π, π])

---

## Model IO

### QwenGR00T (Flow-Matching)
| Component | Input | Output |
|-----------|-------|--------|
| QwenVL | images + instructions | hidden_states [B, L, H] |
| FlowmatchingActionHead | vl_embs, actions, state | loss (training) / pred_actions (inference) |
| Action Shape | - | [B, action_horizon, action_dim] |

**Current**: `action_dim=7`, `action_horizon=16` (configurable)

### QwenOFT (Action Token + MLP)
| Component | Input | Output |
|-----------|-------|--------|
| QwenVL | images + instructions (with action tokens) | hidden_states [B, L, H] |
| MLP Action Head | action_queries [B, chunk_len, H] | pred_actions [B, chunk_len, action_dim] |
| Loss | L1 loss between pred and target |

### Target Output Modes
- **PV**: `[B, H, 6]` - (x, y, z, vx, vy, vz)
- **PVA**: `[B, H, 9]` - (x, y, z, vx, vy, vz, ax, ay, az)
- **Both**: Dual heads, weighted loss combination

---

## Training

### Current Training Configuration
```yaml
trainer:
  max_train_steps: 100000
  num_warmup_steps: 5000
  save_interval: 5000
  eval_interval: 100
  learning_rate:
    base: 1e-05
    qwen_vl_interface: 1.0e-05
    action_model: 1.0e-04
  lr_scheduler_type: cosine_with_min_lr
  gradient_clipping: 1.0
  gradient_accumulation_steps: 1
```

### LoRA Integration (TO BE IMPLEMENTED)
**Current Status**: No PEFT/LoRA integration found.

**Target Modules** (based on Qwen architecture):
- `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention)
- `gate_proj`, `up_proj`, `down_proj` (MLP)

### Training Modes
| Mode | Description | Default |
|------|-------------|---------|
| LoRA | Parameter-efficient fine-tuning | **Yes** |
| SFT | Full supervised fine-tuning | No |

---

## Loss/Metric

### Current Loss Implementation
| Model | Loss | Location |
|-------|------|----------|
| GR00T | MSE on velocity: `((pred - velocity) ** 2).mean()` | `GR00T_ActionHeader.py:317` |
| OFT | L1: `nn.L1Loss()` | `QwenOFT.py:89` |

### Target Loss Suite (TO BE IMPLEMENTED)
| Loss | Formula | Weight Key |
|------|---------|------------|
| Base (Huber/L1) | `huber(pred - gt)` | `lambda_base` |
| RMSE | `sqrt(mean((pred-gt)^2) + eps)` | `lambda_rmse` |
| Endpoint | `\|p_pred[H-1] - p_gt[H-1]\|_2` | `lambda_endpoint` |
| Smoothness | `mean(\|u_{t+1} - u_t\|)` | `lambda_smooth` |
| Physics Consistency | `SmoothL1(p_{t+1} - (p_t + v_t*dt + 0.5*a_t*dt^2))` | `lambda_physics` |
| Directional Intent | `mean(1 - cos(d_pred, d_gt))` | `lambda_dir` |
| Soft-DTW | DTW-based trajectory loss | `lambda_dtw` (optional) |

### Metrics
| Metric | Description |
|--------|-------------|
| DTW | Dynamic Time Warping distance |
| NDTW | Normalized DTW (0-1 range) |
| ATE | Absolute Trajectory Error |
| FDE | Final Displacement Error |

---

## Experiments

### Planned Experiment Matrix
| Exp ID | Model | Input Mode | Output Mode | Instr Type | Train Mode |
|--------|-------|------------|-------------|------------|------------|
| exp001 | qwen3-gr00t | PVA | PVA | unified | lora |
| exp002 | qwen3-gr00t | PVA | PVA | unified | sft |
| exp003 | qwen3-gr00t | PV | PV | unified | lora |
| exp004 | qwen3-oft | PVA | PVA | unified | lora |
| exp005 | qwen3-gr00t | PVA | PVA | raw | lora |

### Launch Commands (TO BE FINALIZED)
```bash
# LoRA default (PVA, unified, gr00t)
python -m starVLA.training.train_starvla \
    --config_yaml starVLA/config/training/uav_vla.yaml \
    model=qwen3-gr00t input_mode=PVA output_mode=PVA \
    instr_type=unified train.mode=lora

# SFT comparison
python -m starVLA.training.train_starvla \
    --config_yaml starVLA/config/training/uav_vla.yaml \
    model=qwen3-gr00t input_mode=PVA output_mode=PVA \
    instr_type=unified train.mode=sft
```

---

## Changelog

| Date | Change | Files |
|------|--------|-------|
| 2026-01-22 | Initial project audit | CLAUDE.md (created) |
| 2026-01-22 | Analyzed data format (CSV 37 columns) | - |
| 2026-01-22 | Identified missing instruction fields | - |
| 2026-01-22 | Identified missing StateManager | - |
| 2026-01-22 | Identified missing LoRA integration | - |

---

## Open Issues

### Critical
1. **Missing instruction fields**: JSON files lack `instruction`/`instruction_unified`
   - **Solution**: Generate from metadata or add instruction generation pipeline

2. **Empty image_path**: CSV `image_path` column is empty in samples
   - **Solution**: Verify data collection or implement path inference from metadata

3. **No StateManager**: Must implement P/V/A composition and local frame transform

4. **No LoRA**: Must integrate PEFT for parameter-efficient training

### Medium Priority
5. **Loss functions**: Only basic MSE/L1 exists, need full suite
6. **Metrics**: No DTW/NDTW implementation found
7. **Hydra**: Current config uses OmegaConf but not full Hydra

### Low Priority
8. **Data frequency**: ~18Hz in data, need to verify 5Hz assumption
9. **Multi-GPU**: Accelerate/DeepSpeed exists but needs validation

---

## Next Steps

1. [x] Complete Step 0: Project structure audit
2. [ ] Step 1: Detailed audit of loss/metric/training
3. [ ] Step 2: Implement UAV dataloader with image_path, JSON, local frame, StateManager
4. [ ] Step 3: Simplify models to qwen3-gr00t/oft only, add PV/PVA heads
5. [ ] Step 4: Implement LossManager with full loss suite
6. [ ] Step 5: Integrate LoRA + preserve SFT path
7. [ ] Step 6: Hydra/WandB integration
8. [ ] Step 7: Run experiments
