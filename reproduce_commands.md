# Reproduce Commands

Run commands from:

```powershell
E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\codes\VGG_BatchNorm
```

Use the project-local Python environment:

```powershell
& "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe"
```

## Environment Check

```powershell
& "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe" -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## BN Comparison

```powershell
& "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe" VGG_Loss_Landscape.py --mode smoke --dataset cifar10 --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --tag bn_compare_e20
```

## Loss Landscape

```powershell
& "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe" VGG_Loss_Landscape.py --mode loss-landscape --dataset cifar10 --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --learning-rates 0.001 0.002 0.0001 0.0005 --tag loss_landscape_e20
```

## Main Task Experiments

AdamW with weight decay:

```powershell
& "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe" VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_bn --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adamw --weight-decay 0.0001 --tag main_task_e20
```

Dropout:

```powershell
& "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe" VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_dropout --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adam --tag main_task_e20
```

Light model:

```powershell
& "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe" VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_light --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adam --tag main_task_e20
```

LeakyReLU activation:

```powershell
& "E:\University knowledge\da3xia\Deep learning\HW3\PJ2_2026\.venv\Scripts\python.exe" VGG_Loss_Landscape.py --mode train --dataset cifar10 --model vgg_a_bn_leaky --epochs 20 --n-items -1 --batch-size 128 --num-workers 2 --lr 0.001 --optimizer adam --tag main_task_e20
```

## Key Outputs

- Main result table: `codes/VGG_BatchNorm/reports/logs/main_task_e20_summary.md`
- Main result JSON: `codes/VGG_BatchNorm/reports/logs/main_task_e20_summary.json`
- Best checkpoint: `codes/VGG_BatchNorm/reports/models/main_task_e20_vgg_a_bn_adamw_wd0.0001_lr0.001_best.pt`
- BN comparison figure: `codes/VGG_BatchNorm/reports/figures/bn_compare_e20_combined.png`
- Loss landscape figure: `codes/VGG_BatchNorm/reports/figures/loss_landscape_e20_zoom_after100.png`
- Main task accuracy figure: `codes/VGG_BatchNorm/reports/figures/main_task_e20_accuracy_comparison.png`
