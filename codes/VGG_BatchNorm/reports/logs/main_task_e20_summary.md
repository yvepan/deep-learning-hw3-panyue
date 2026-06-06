| Rank | Experiment | Params | Best Val Acc | Test Error | Best Epoch | Purpose |
|---:|---|---:|---:|---:|---:|---|
| 1 | VGG-A + BN + AdamW | 9,758,474 | 83.02% | 16.98% | 14 | optimizer and L2 regularization |
| 2 | VGG-A + BN + LeakyReLU | 9,758,474 | 82.93% | 17.07% | 18 | activation comparison |
| 3 | VGG-A + BN, higher LR | 9,758,474 | 82.85% | 17.15% | 19 | learning-rate sensitivity |
| 4 | VGG-A + BN | 9,758,474 | 82.78% | 17.22% | 19 | BN component |
| 5 | Baseline VGG-A | 9,750,922 | 77.63% | 22.37% | 16 | baseline network |
| 6 | VGG-A + Dropout | 9,750,922 | 74.72% | 25.28% | 11 | dropout regularization |
| 7 | VGG-A Light | 285,162 | 70.32% | 29.68% | 9 | fewer filters/neurons |
