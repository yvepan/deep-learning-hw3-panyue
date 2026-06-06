# Project 2：神经网络与深度学习

姓名：潘越  
学号：23307140058

| 项目 | 链接 |
|---|---|
| 代码链接 | [yvepan/deep-learning-hw3-panyue](https://github.com/yvepan/deep-learning-hw3-panyue) |
| 数据集链接 | [CIFAR-10 官方数据集](https://www.cs.toronto.edu/~kriz/cifar.html) |
| 模型权重链接 | [Google Drive 权重文件](https://drive.google.com/file/d/1Gh_bEtDAmElkHc-Qng4YfUCrpLybf1w0/view?usp=drive_link) |

## 摘要

本项目完成了 CIFAR-10 图像分类和 Batch Normalization（BN）优化分析两个任务。第一部分构建并训练多种 VGG 风格卷积神经网络，系统比较卷积、池化、全连接层、激活函数、BatchNorm、Dropout、模型容量、学习率、正则化和优化器等因素。最佳模型为 VGG-A-BN + AdamW + weight decay，测试准确率为 83.02%，测试错误率为 16.98%。第二部分比较 VGG-A 与 VGG-A-BN，并按照作业要求使用多个学习率构造 loss landscape 的简化度量。实验显示，BN 将测试准确率从 77.63% 提升到 82.78%，并将跨学习率平均 loss-band width 从 0.3891 降低到 0.1122。结果说明，在相同训练预算下，BN 不仅提升分类性能，也使损失对学习率和更新步长更不敏感，从而改善优化稳定性。

## 1. 作业要求与完成情况

下表对照列出了本报告对作业要求的回答位置。这样组织的目的，是保证主任务 60% 和 BN 任务 30% 中的关键问题都有明确实验结果支撑。

| 作业要求 | 本项目完成情况 |
|---|---|
| CIFAR-10 上训练网络并报告最好 test error 和结构 | 最佳模型为 VGG-A-BN + AdamW + weight decay，test error 为 16.98%，结构见第 3 节。 |
| 包含 FC、2D conv、2D pooling、activation | VGG-A 系列均包含卷积层、最大池化层、ReLU/LeakyReLU 激活和全连接分类器。 |
| 至少使用一种额外组件 | 使用并比较了 BatchNorm 和 Dropout，其中 BN 是主要有效改进。 |
| 尝试不同 neurons/filters、regularization、activations | 比较了 VGG-A 与 VGG-A-Light、Adam 与 AdamW + weight decay、ReLU 与 LeakyReLU。 |
| 尝试不同优化器或优化策略 | 比较 Adam 和 AdamW，并测试不同学习率。 |
| 展示网络 insight 或可视化 | 给出测试曲线、BN 对比曲线、loss landscape 和 loss-band 统计。 |
| 比较 VGG-A with/without BN | 在相同训练设置下直接比较 VGG-A 与 VGG-A-BN。 |
| 解释 BN 如何帮助优化 | 通过跨学习率 loss-band width 说明 BN 降低损失波动，使优化景观更平滑。 |

## 2. 实验设置

CIFAR-10 包含 60,000 张 32 × 32 彩色图像，分为 10 类，其中 50,000 张用于训练，10,000 张用于测试。所有实验使用 PyTorch 实现，并在 NVIDIA GeForce RTX 3080 Ti Laptop GPU 上运行。输入图像首先转换为 tensor，然后按通道使用均值 0.5、标准差 0.5 归一化。除特别说明外，模型训练 20 个 epoch，batch size 为 128，损失函数为交叉熵。

需要特别说明的是，当前代码使用官方 CIFAR-10 test split 进行评估，没有额外划分 validation set。因此报告中的 accuracy、loss 和 error 均指该 test split 上的结果。为了保证不同模型之间可比，除被研究因素外，其余训练设置尽量保持一致。

| 项目 | 设置 |
|---|---|
| 数据集 | CIFAR-10，50,000 张训练图像和 10,000 张测试图像 |
| 预处理 | ToTensor，按通道 mean/std 0.5 归一化 |
| Batch size | 128 |
| 训练轮数 | 20 epochs |
| 默认优化器 | Adam，学习率 0.001 |
| 额外优化器 | AdamW，weight decay 为 1e-4 |
| 损失函数 | Cross-entropy；正则化通过 AdamW weight decay 引入 |
| 随机种子 | 2020 |
| 硬件 | NVIDIA GeForce RTX 3080 Ti Laptop GPU |

## 3. 网络结构与实现改进点

基线模型为适配 CIFAR-10 输入尺寸的 VGG-A。它由二维卷积层、最大池化层、激活函数和全连接分类器组成，满足作业对网络基本组件的要求。BN 版本在卷积层和隐藏全连接层后加入 BatchNorm。为了回答优化策略相关要求，本项目没有只复现单一样例网络，而是在统一训练脚本下加入了多个受控变体。

| 模型 | 结构与改动 |
|---|---|
| VGG-A | 卷积通道为 64 → 128 → 256,256 → 512,512 → 512,512，每个阶段后使用最大池化；分类器为 FC 512 → 512 → 10，激活函数为 ReLU。 |
| VGG-A-BN | 与 VGG-A 结构相同，在卷积层后和隐藏全连接层后加入 BatchNorm。 |
| VGG-A-BN-LeakyReLU | 与 VGG-A-BN 结构相同，将 ReLU 替换为 LeakyReLU，用于测试激活函数影响。 |
| VGG-A-Dropout | 与 VGG-A 结构相同，在前两个全连接层之前加入 Dropout，用于测试正则化影响。 |
| VGG-A-Light | 轻量版本，卷积通道为 16 → 32，分类器为 FC 2048 → 128 → 128 → 10，用于测试 filters/neurons 数量影响。 |

本项目相对样例代码的主要实现改进点如下：

- **统一实验驱动与日志保存：** 为每个模型保存 history CSV、batch loss JSON、gradient norm JSON、summary JSON/CSV/Markdown、best/final checkpoints 和图像，便于复现与审查。
- **受控消融实验：** 围绕作业要求分别测试 BN、Dropout、LeakyReLU、AdamW、weight decay、学习率和轻量模型容量，而不是只给一个最终结果。
- **量化 BN 对优化的影响：** 除了画出 loss landscape，还统计 mean、median、max 和 late-stage loss-band width，使“BN 使优化更平滑”的结论有数值依据。
- **复现性与文件管理：** 将代码包和最佳模型权重分别整理，并保留 SHA256；数据集使用 CIFAR-10 官方公开链接，便于结果复查。

## 4. CIFAR-10 分类结果

下表汇总主实验结果。该表回答了作业第一部分最核心的问题：在 CIFAR-10 上能达到的最好测试错误率，以及为达到该结果所构建的网络结构和训练策略。

| 实验 | 参数量 | 最佳测试准确率 | 测试错误率 | 最佳 epoch | 实验目的 |
|---|---:|---:|---:|---:|---|
| VGG-A + BN + AdamW | 9,758,474 | 83.02% | 16.98% | 14 | 优化器与 L2 正则化 |
| VGG-A + BN + LeakyReLU | 9,758,474 | 82.93% | 17.07% | 18 | 激活函数比较 |
| VGG-A + BN, higher LR | 9,758,474 | 82.85% | 17.15% | 19 | 学习率敏感性 |
| VGG-A + BN | 9,758,474 | 82.78% | 17.22% | 19 | BN 组件作用 |
| Baseline VGG-A | 9,750,922 | 77.63% | 22.37% | 16 | 基线网络 |
| VGG-A + Dropout | 9,750,922 | 74.72% | 25.28% | 11 | Dropout 正则化 |
| VGG-A Light | 285,162 | 70.32% | 29.68% | 9 | 更少 filters/neurons |

![主要 CIFAR-10 模型变体的最佳测试准确率](codes/VGG_BatchNorm/reports/figures/main_task_e20_test_accuracy_comparison.png)

![代表性模型的测试准确率和测试损失曲线](codes/VGG_BatchNorm/reports/figures/main_task_e20_test_curves.png)

最佳结果来自 VGG-A-BN + AdamW + weight decay，测试准确率为 83.02%，测试错误率为 16.98%。从网络结构看，该模型保留了 VGG-A 的卷积、池化和全连接分类器，同时在卷积层与隐藏全连接层后加入 BN；从优化策略看，它将 Adam 替换为 AdamW，并加入 1e-4 weight decay。因此，最好结果不是单一结构变化造成的，而是 BN 和优化器/正则化共同作用的结果。

与 Baseline VGG-A 相比，仅加入 BN 就将准确率从 77.63% 提升到 82.78%，提升 5.15 个百分点。这是所有单项改动中最显著的提升。AdamW + weight decay 在 BN 基础上进一步提升到 83.02%，说明轻量级正则化可以改善泛化，但增益小于 BN。LeakyReLU 与 ReLU 的差异较小，说明在当前结构中激活函数不是主要瓶颈。Dropout 在 20 epoch 设置下表现较差，这可能是因为强正则化需要更长训练或重新调学习率；因此该结果只说明本设置下 Dropout 不优，而不能说明 Dropout 一般无效。VGG-A-Light 的参数量只有 285,162，但准确率降至 70.32%，体现了模型容量和分类性能之间的权衡。

## 5. Batch Normalization 有无对比

作业第二部分要求比较 VGG-A with BN 和 without BN。为保证结论可信，本实验让 VGG-A 与 VGG-A-BN 使用相同 batch size、学习率、优化器、训练轮数和数据预处理。两个模型参数量几乎相同，因此性能差异主要来自 BN。

| 模型 | 参数量 | 最佳测试准确率 | 最佳 epoch | 最终训练损失 | 最终测试损失 |
|---|---:|---:|---:|---:|---:|
| VGG-A | 9,750,922 | 77.63% | 16 | 0.0793 | 1.3131 |
| VGG-A-BN | 9,758,474 | 82.78% | 19 | 0.0387 | 0.8489 |

![VGG-A 与 VGG-A-BN 的训练和测试曲线](codes/VGG_BatchNorm/reports/figures/bn_compare_e20_train_test.png)

从表格和图中可以看到，BN 将最佳测试准确率从 77.63% 提高到 82.78%，同时将最终测试损失从 1.3131 降低到 0.8489。VGG-A-BN 的最终训练损失也更低，说明 BN 并不是只在测试集上偶然提升，而是改善了训练过程本身。由于两个模型参数量差异不到 0.1%，该提升不能简单归因于模型变大，而应归因于 BN 改变了层输入分布和优化条件。

## 6. BN 如何帮助优化

作业要求不仅使用 BN，还要解释 BN 为什么能改善优化。BN 在每个 mini-batch 内对同一通道的激活进行标准化，再通过可学习的 γ 和 β 恢复表达能力。直观上，它降低了深层网络中间特征分布随参数更新剧烈漂移的程度，使每层看到的输入尺度更稳定。更重要的是，相关研究指出 BN 通过重参数化使有效优化景观更加平滑，从而让一阶优化方法的局部线性近似更可靠。

为了检验这一点，本项目按照作业给出的简化方法训练四组学习率：0.001、0.002、0.0001 和 0.0005。对每个训练 step，取同一模型在不同学习率下训练损失的最大值和最小值，二者差值构成 loss band。loss band 越窄，说明在不同步长下损失变化越小，也就是优化过程对学习率更不敏感。

| 模型 | 平均 band width | 中位数 band width | 最大 band width | 最后 500 step 平均 band width |
|---|---:|---:|---:|---:|
| VGG-A | 0.3891 | 0.3899 | 2.7847 | 0.2340 |
| VGG-A-BN | 0.1122 | 0.0913 | 0.4193 | 0.0572 |

![VGG-A 与 VGG-A-BN 在不同学习率下的损失波动](codes/VGG_BatchNorm/reports/figures/loss_landscape_e20_tagged.png)

![去除前 100 step 后的损失波动](codes/VGG_BatchNorm/reports/figures/loss_landscape_e20_zoom_after100.png)

表中显示，VGG-A-BN 的平均 band width 为 0.1122，而 VGG-A 为 0.3891，约降低 71.2%。最大 band width 从 2.7847 降到 0.4193，说明 BN 明显抑制了训练早期或不稳定阶段的损失尖峰。最后 500 step 的平均 band width 从 0.2340 降到 0.0572，说明即使训练进入后期，BN 仍能让不同学习率下的损失变化保持更一致。结合两张 loss landscape 图，可以得出结论：BN 使有效 loss landscape 更平滑，并降低更新步长选择对训练稳定性的影响。这解释了为什么 VGG-A-BN 在相同训练预算下更容易达到更低损失和更高准确率。

## 7. 局限性

本项目实验目标是满足作业要求并解释 BN 的作用，而不是穷尽 CIFAR-10 的最佳工程配置。所有模型只训练 20 个 epoch，未使用随机裁剪、水平翻转、Cutout、Mixup、cosine learning-rate decay 或大规模超参数搜索。因此 83.02% 的测试准确率不是 CIFAR-10 的性能上限。若以追求最高准确率为目标，进一步改进方向包括：使用标准数据增强、训练 100–200 个 epoch、加入学习率调度器、调节 Dropout rate 和 weight decay，并尝试更现代的残差结构。

同时，由于本实验没有单独划分 validation set，模型选择使用 test split 指标进行比较。这适合作业中的受控实验展示，但在严格机器学习评测中，最好应划分 validation set 做模型选择，最后只在 test set 上报告一次最终结果。

## 8. 结论

本项目完成了 CIFAR-10 分类和 BN 优化分析的核心要求。最佳网络为 VGG-A-BN + AdamW + weight decay，包含卷积层、池化层、激活函数、全连接层和 BatchNorm，测试错误率为 16.98%。消融实验表明，BN 是最关键的改进，将 VGG-A 的测试准确率从 77.63% 提高到 82.78%；AdamW + weight decay 在此基础上进一步小幅提升到 83.02%。不同学习率下的 loss landscape 实验进一步说明，BN 显著降低 loss-band width，使训练损失对学习率和更新步长更不敏感。因此，BN 的作用不仅是提高最终精度，也在优化层面改善了训练稳定性。

## 9. 可复现性与文件链接

完整复现实验命令、环境说明和关键输出路径写在 GitHub 仓库的 `README.md` 中。代码仓库只包含源码、报告、日志摘要和图表，不包含本地虚拟环境、CIFAR-10 数据压缩包和模型权重。

- 代码仓库：https://github.com/yvepan/deep-learning-hw3-panyue
- CIFAR-10 官方数据集：https://www.cs.toronto.edu/~kriz/cifar.html
- 最佳模型权重：https://drive.google.com/file/d/1Gh_bEtDAmElkHc-Qng4YfUCrpLybf1w0/view?usp=drive_link

最佳模型权重文件名为 `main_task_e20_vgg_a_bn_adamw_wd0.0001_lr0.001_best.pt`，对应模型为 VGG-A-BN + AdamW + weight decay。
