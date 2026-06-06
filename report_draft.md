# Project 2：神经网络与深度学习

姓名：潘越  
学号：23307140058  
代码链接：https://github.com/yvepan/deep-learning-hw3-panyue  
数据集链接：https://www.cs.toronto.edu/~kriz/cifar.html  
模型权重链接：https://drive.google.com/file/d/1Gh_bEtDAmElkHc-Qng4YfUCrpLybf1w0/view?usp=drive_link

## 摘要

本项目完成 CIFAR-10 分类和 Batch Normalization 优化分析。最佳模型为 VGG-A + BN + AdamW + weight decay，测试准确率为 83.02%，测试错误率为 16.98%。BN 将 VGG-A 的测试准确率从 77.63% 提升到 82.78%，并将跨学习率平均 loss-band width 从 0.3891 降低到 0.1122，说明 BN 能降低损失波动，使优化过程更加稳定。

## 作业要求对应

- 网络包含 FC、2D convolution、2D pooling 和 activation。
- 额外组件包含 BatchNorm 和 Dropout。
- 优化策略包含不同 filters/neurons、不同 activations、Adam/AdamW、weight decay、不同学习率。
- 可视化包含主实验测试曲线、BN 对比曲线和 loss landscape。
- BN 分析包含有无 BN 对比，以及 BN 如何帮助优化的数值解释。

## 主实验结果

| 排名 | 实验 | 参数量 | 最佳测试准确率 | 测试错误率 | 最佳 epoch | 目的 |
|---:|---|---:|---:|---:|---:|---|
| 1 | VGG-A + BN + AdamW | 9,758,474 | 83.02% | 16.98% | 14 | 优化器与 L2 正则化 |
| 2 | VGG-A + BN + LeakyReLU | 9,758,474 | 82.93% | 17.07% | 18 | 激活函数比较 |
| 3 | VGG-A + BN, lr=0.002 | 9,758,474 | 82.85% | 17.15% | 19 | 学习率敏感性 |
| 4 | VGG-A + BN | 9,758,474 | 82.78% | 17.22% | 19 | BN 组件作用 |
| 5 | Baseline VGG-A | 9,750,922 | 77.63% | 22.37% | 16 | 基线网络 |
| 6 | VGG-A + Dropout | 9,750,922 | 74.72% | 25.28% | 11 | Dropout 正则化 |
| 7 | VGG-A Light | 285,162 | 70.32% | 29.68% | 9 | 更少 filters/neurons |

## BN 对比

| 模型 | 参数量 | 最佳测试准确率 | 最佳 epoch | 最终训练损失 | 最终测试损失 |
|---|---:|---:|---:|---:|---:|
| VGG-A | 9,750,922 | 77.63% | 16 | 0.0793 | 1.3131 |
| VGG-A-BN | 9,758,474 | 82.78% | 19 | 0.0387 | 0.8489 |

BN 将测试准确率提高 5.15 个百分点，并降低最终测试损失。由于两个模型参数量几乎相同，该提升主要来自 BN 对训练过程的改善。

## Loss Landscape

| 模型 | Mean Width | Median Width | Max Width | Last 500-Step Mean Width |
|---|---:|---:|---:|---:|
| VGG-A | 0.3891 | 0.3899 | 2.7847 | 0.2340 |
| VGG-A-BN | 0.1122 | 0.0913 | 0.4193 | 0.0572 |

Loss landscape 实验使用 0.001、0.002、0.0001 和 0.0005 四个学习率。BN 模型的 loss band 明显更窄，说明 BN 能降低损失对学习率的敏感性，使有效优化景观更加平滑。

## 实现改进点

- 建立统一训练、日志和图表生成流程。
- 保存 history、batch loss、gradient norm、summary 和 checkpoint，便于复现。
- 在样例 VGG-A/VGG-A-BN 之外加入 AdamW、weight decay、LeakyReLU、Dropout 和轻量模型消融。
- 对 loss landscape 进行 mean、median、max 和 late-stage width 量化，而不只是展示图片。
- 整理 `upload_assets` 目录，将模型权重和代码包分文件夹放好；数据集使用 CIFAR-10 官方公开链接，避免重复上传。

## 结论

最佳模型为 VGG-A-BN + AdamW + weight decay，测试错误率为 16.98%。BN 是最关键的改进，不仅提升准确率，也显著降低不同学习率下的损失波动，说明 BN 能改善优化稳定性。
