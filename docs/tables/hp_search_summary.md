# Hyperparameter Search Results Summary
Total experiments: 14

## Top-5 Configurations

| Rank | Run ID | Best NDTW | Best Step | NDTW Std | lr_base | lr_vlm | warmup | diffusion |
|------|--------|-----------|-----------|----------|---------|--------|--------|----------|
| 1 | lr5e-05_vlm5e-06_w200_d8 | 0.7193 | 4000 | 0.1386 | 5e-05 | 5e-06 | 200 | 8 |
| 2 | lr1e-04_vlm1e-05_w200_d4 | 0.7184 | 4000 | 0.1362 | 1e-04 | 1e-05 | 200 | 4 |
| 3 | lr1e-04_vlm5e-06_w200_d8 | 0.7149 | 4000 | 0.1375 | 1e-04 | 5e-06 | 200 | 8 |
| 4 | lr5e-05_vlm1e-05_w200_d4 | 0.7094 | 4000 | 0.1378 | 5e-05 | 1e-05 | 200 | 4 |
| 5 | lr1e-04_vlm1e-05_w200_d8 | 0.7085 | 4000 | 0.1317 | 1e-04 | 1e-05 | 200 | 8 |

## Key Findings

- **Best configuration**: lr5e-05_vlm5e-06_w200_d8
  - NDTW: 0.7193 ± 0.1386
  - Best step: 4000
  - Hyperparameters: lr_base=5e-05, lr_vlm=5e-06, warmup=200, diffusion_steps=8

- **NDTW range**: [0.6741, 0.7193]
- **Mean NDTW**: 0.7016 ± 0.0116
