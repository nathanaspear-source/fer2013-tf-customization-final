# Results

## Model comparison

| Model | Params | Best val acc | Test acc | Test macro-F1 | Test top-5 | Size (MB) | Latency (ms/img) | Train time (min) |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 94,247 | 48.1% | 48.7% | 0.384 | 95.1% | 1.18 | 2.88 | 12.4 |
| Augmented CNN | 94,247 | 47.7% | 48.2% | 0.364 | 96.2% | 1.18 | 2.82 | 10.3 |
| Custom (Swish, CE, ResidualConv + SE) | 107,672 | 56.8% | 58.3% | 0.492 | 98.0% | 1.40 | 12.12 | 13.6 |
| Custom (ReLU, CE, ResidualConv + SE) (best custom) | 107,672 | 59.1% | 59.8% | 0.545 | 98.7% | 1.40 | 11.87 | 13.4 |

## Activation ablation (CE, ResidualConv + SE)

| Variant | Params | Best val acc | Test acc | Test macro-F1 | Test top-5 |
|---|---|---|---|---|---|
| ReLU | 107,672 | 59.1% | 59.8% | 0.545 | 98.7% |
| Swish | 107,672 | 56.8% | 58.3% | 0.492 | 98.0% |
| Hard-Swish | 107,672 | 56.6% | 57.0% | 0.498 | 98.4% |

## Loss ablation (Swish, ResidualConv + SE)

| Variant | Params | Best val acc | Test acc | Test macro-F1 | Test top-5 |
|---|---|---|---|---|---|
| Cross-entropy | 107,672 | 56.8% | 58.3% | 0.492 | 98.0% |
| Label smoothing (0.1) | 107,672 | 57.6% | 56.9% | 0.479 | 97.6% |
| Focal (gamma 2) | 107,672 | 56.8% | 56.3% | 0.506 | 98.9% |

## Layer ablation (Swish, CE)

| Variant | Params | Best val acc | Test acc | Test macro-F1 | Test top-5 |
|---|---|---|---|---|---|
| ResidualConv + SE | 107,672 | 56.8% | 58.3% | 0.492 | 98.0% |
| Plain conv, no SE | 94,471 | 54.0% | 54.1% | 0.463 | 97.0% |
