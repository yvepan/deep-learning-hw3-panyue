# 深度学习 Project 2：CIFAR-10 与 Batch Normalization

姓名：潘越  
学号：23307140058

本目录包含 Project 2 的代码实现、实验日志、图表、模型结果和 Markdown 版最终报告。

## 项目概述

本项目完成两部分任务：

1. 在 CIFAR-10 上训练并优化神经网络，报告最好测试错误率和模型结构。
2. 比较 VGG-A with/without Batch Normalization，并通过 loss landscape 分析 BN 如何帮助优化。

最佳模型为 `VGG-A + BN + AdamW + weight decay`，测试准确率为 83.02%，测试错误率为 16.98%。

| 模型 | 最佳测试准确率 | 测试错误率 | 参数量 |
|---|---:|---:|---:|
| VGG-A + BN + AdamW | 83.02% | 16.98% | 9,758,474 |
| VGG-A + BN + LeakyReLU | 82.93% | 17.07% | 9,758,474 |
| VGG-A + BN, lr=0.002 | 82.85% | 17.15% | 9,758,474 |
| VGG-A + BN | 82.78% | 17.22% | 9,758,474 |
| Baseline VGG-A | 77.63% | 22.37% | 9,750,922 |
| VGG-A + Dropout | 74.72% | 25.28% | 9,750,922 |
| VGG-A Light | 70.32% | 29.68% | 285,162 |

BN 的 loss landscape 实验显示，跨学习率平均 loss-band width 从 `0.3891` 降低到 `0.1122`，说明 BN 能降低损失波动，使优化过程更加稳定。

## 目录结构

```text
PJ2_2026/
├─ final_report.md                  Markdown 版最终报告，用于导出 PDF
├─ README.md                        本说明文件
├─ report_draft.md                  中文报告草稿
├─ reproduce_commands.md            复现实验命令
├─ final_submission_checklist.md    提交前检查清单
├─ submission_manifest.md           关键文件大小和 SHA256
├─ codes/VGG_BatchNorm/             训练代码、日志、图表、原始模型权重和本地数据集
├─ submission_package/              GitHub 代码包
└─ upload_assets/                   上传用文件，已按权重/代码包分好类
```

## 提交链接

- GitHub 代码链接：https://github.com/yvepan/deep-learning-hw3-panyue
- 数据集链接：https://www.cs.toronto.edu/~kriz/cifar.html
- 模型权重链接：https://drive.google.com/file/d/1Gh_bEtDAmElkHc-Qng4YfUCrpLybf1w0/view?usp=drive_link

说明：CIFAR-10 是公开数据集，因此报告里使用官方数据集链接，不重复上传本地数据集压缩包。

## 上传用文件

为了方便提交，已将需要上传或已上传的文件整理到 `upload_assets`：

- 代码包：`upload_assets/code_package/PJ2_2026_code_package.zip`
- 最佳模型权重：`upload_assets/model_weights/main_task_e20_vgg_a_bn_adamw_wd0.0001_lr0.001_best.pt`
- 上传说明：`upload_assets/UPLOAD_README.md`

代码包不包含 `.venv`、CIFAR-10 数据集、模型权重、raw batch logs 或临时文件。代码、数据集和模型权重链接已在报告中列出。

## 重要文件

- `final_report.md`：Markdown 版最终报告，用于导出 PDF。
- `reproduce_commands.md`：完整复现实验命令。
- `submission_manifest.md`：关键文件大小和 SHA256 清单。
- `codes/VGG_BatchNorm/VGG_Loss_Landscape.py`：训练与实验主程序。
- `codes/VGG_BatchNorm/models/vgg.py`：VGG 模型定义。
- `codes/VGG_BatchNorm/data/loaders.py`：CIFAR-10 数据加载器。

## 关键输出

- 主实验结果表：`codes/VGG_BatchNorm/reports/logs/main_task_e20_summary.md`
- BN/loss landscape 统计：`codes/VGG_BatchNorm/reports/logs/loss_landscape_e20_band_stats.json`
- 主实验准确率图：`codes/VGG_BatchNorm/reports/figures/main_task_e20_test_accuracy_comparison.png`
- 主实验曲线图：`codes/VGG_BatchNorm/reports/figures/main_task_e20_test_curves.png`
- BN 对比图：`codes/VGG_BatchNorm/reports/figures/bn_compare_e20_train_test.png`
- Loss landscape 图：`codes/VGG_BatchNorm/reports/figures/loss_landscape_e20_zoom_after100.png`
- 最佳模型权重：`codes/VGG_BatchNorm/reports/models/main_task_e20_vgg_a_bn_adamw_wd0.0001_lr0.001_best.pt`

## 实验环境

- Python 3.12
- PyTorch `2.12.0+cu126`
- torchvision `0.27.0+cu126`
- CUDA 可用，GPU 为 NVIDIA GeForce RTX 3080 Ti Laptop GPU

依赖项记录在 `requirements.txt` 中。

## 复现实验

训练和绘图命令应从以下目录运行：

```powershell
Set-Location "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\codes\VGG_BatchNorm"
```

使用项目本地 Python 环境：

```powershell
$PY = "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe"
```

### 环境检查

```powershell
& $PY -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

### BN 对比实验

该命令训练 VGG-A 和 VGG-A-BN，并生成二者训练/测试曲线。

```powershell
& $PY VGG_Loss_Landscape.py --mode smoke --dataset cifar10 --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --tag bn_compare_e20
```

### Loss Landscape 实验

该命令使用 `0.001`、`0.002`、`0.0001`、`0.0005` 四个学习率训练 VGG-A 和 VGG-A-BN，并生成 loss-band 图和统计结果。

```powershell
& $PY VGG_Loss_Landscape.py --mode loss-landscape --dataset cifar10 --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --learning-rates 0.001 0.002 0.0001 0.0005 --tag loss_landscape_e20
```

### 主实验模型

VGG-A + BN + AdamW + weight decay：

```powershell
& $PY VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_bn --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adamw --weight-decay 0.0001 --tag main_task_e20
```

VGG-A + Dropout：

```powershell
& $PY VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_dropout --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adam --tag main_task_e20
```

VGG-A Light：

```powershell
& $PY VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_light --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adam --tag main_task_e20
```

VGG-A + BN + LeakyReLU：

```powershell
& $PY VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_bn_leaky --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adam --tag main_task_e20
```

VGG-A + BN，较高学习率：

```powershell
& $PY VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_bn --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.002 --optimizer adam --tag main_task_e20
```

Baseline VGG-A：

```powershell
& $PY VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adam --tag main_task_e20
```
