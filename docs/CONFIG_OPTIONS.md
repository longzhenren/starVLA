# UAV-VLA Configuration Options Reference

## Quick Start

```bash
# Default training (GR00T + PVA + LoRA + Balanced Loss)
python -m starVLA.training.train_uav_vla_hydra

# Or use the convenience script
./scripts/run_uav_vla.sh
```

## Configuration Structure

```
config/
├── uav_vla_hydra.yaml    # Main config with Hydra defaults
├── model/
│   ├── gr00t.yaml        # QwenGR00T (Flow-Matching)
│   └── oft.yaml          # QwenOFT (MLP)
├── data/
│   ├── uav_p.yaml        # Position only (3 dim)
│   ├── uav_pv.yaml       # Position + Velocity (6 dim)
│   └── uav_pva.yaml      # Position + Velocity + Acceleration (9 dim)
├── lora/
│   ├── default.yaml      # LoRA enabled (r=16)
│   ├── disabled.yaml     # Full fine-tuning (SFT)
│   └── qlora.yaml        # 4-bit QLoRA
├── loss/
│   ├── minimal.yaml      # Base + Endpoint only
│   ├── balanced.yaml     # All losses balanced
│   └── physics_heavy.yaml # Heavy physics consistency
└── metrics/
    └── default.yaml      # DTW, NDTW, ATE, FDE
```

## Model Options (model=)

| Option | Description | Action Head | Use Case |
|--------|-------------|-------------|----------|
| gr00t | QwenGR00T | Flow-Matching | High-quality trajectories (default) |
| oft | QwenOFT | MLP | Faster training, simpler |

## Data Mode Options (data=)

| Option | Input Mode | Dim | Description |
|--------|------------|-----|-------------|
| uav_p | P | 3 | Position only [x,y,z] |
| uav_pv | PV | 6 | Position + Velocity |
| uav_pva | PVA | 9 | Position + Velocity + Acceleration (default) |

## LoRA Options (lora=)

| Option | LoRA | Rank | Use Case |
|--------|------|------|----------|
| default | Yes | 16 | Parameter-efficient (default) |
| disabled | No | - | Full fine-tuning (SFT) |
| qlora | Yes | 32 | Memory-efficient 4-bit |

## Loss Options (loss=)

| Option | Description | Components |
|--------|-------------|------------|
| minimal | Fast training | Base + Endpoint |
| balanced | Recommended | All with balanced weights |
| physics_heavy | Physical plausibility | Heavy physics + jerk |

## Command Line Examples

```bash
# Default config
python -m starVLA.training.train_uav_vla_hydra

# Custom model and data
python -m starVLA.training.train_uav_vla_hydra model=oft data=uav_pv

# Full fine-tuning
python -m starVLA.training.train_uav_vla_hydra lora=disabled

# Multirun sweep
python -m starVLA.training.train_uav_vla_hydra --multirun model=gr00t,oft

# Debug
python -m starVLA.training.train_uav_vla_hydra trainer.max_train_steps=100 is_debug=true
```

## Predefined Experiments

```bash
./scripts/run_uav_vla.sh exp001  # GR00T + PVA + LoRA
./scripts/run_uav_vla.sh exp002  # GR00T + PVA + SFT
./scripts/run_uav_vla.sh exp003  # GR00T + PV + LoRA
./scripts/run_uav_vla.sh exp004  # OFT + PVA + LoRA
./scripts/run_uav_vla.sh exp005  # GR00T + PVA + Physics-heavy
./scripts/run_uav_vla.sh debug   # Quick debug run
```
