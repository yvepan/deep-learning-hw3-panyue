# Final Submission Checklist

## Completed

- [x] CUDA PyTorch environment prepared inside `.venv`.
- [x] CIFAR-10 dataset downloaded and stored under `codes/VGG_BatchNorm/data`.
- [x] VGG-A baseline implemented and trained.
- [x] VGG-A with BatchNorm implemented and trained.
- [x] Main CIFAR-10 optimization experiments completed:
  - VGG-A baseline
  - VGG-A + BN
  - VGG-A + BN + AdamW + weight decay
  - VGG-A + BN + LeakyReLU
  - VGG-A + Dropout
  - VGG-A Light
- [x] Loss landscape experiment completed with learning rates `0.001`, `0.002`, `0.0001`, `0.0005`.
- [x] Key intermediate results preserved:
  - history CSV files
  - batch loss JSON files
  - gradient norm JSON files
  - best and final model checkpoints
  - generated figures
- [x] Best model selected:
  - `codes/VGG_BatchNorm/reports/models/main_task_e20_vgg_a_bn_adamw_wd0.0001_lr0.001_best.pt`
- [x] Markdown report generated:
  - `final_report.md`
  - `report_draft.md`
- [x] Personal information filled in the report:
  - Name: 潘越
  - Student ID: 23307140058
  - Code link: https://github.com/yvepan/deep-learning-hw3-panyue
  - Dataset link: https://www.cs.toronto.edu/~kriz/cifar.html
  - Model weights link: https://drive.google.com/file/d/1Gh_bEtDAmElkHc-Qng4YfUCrpLybf1w0/view?usp=drive_link
- [x] Reproducibility command list generated:
  - `reproduce_commands.md`
- [x] Submission asset manifest generated:
  - `submission_manifest.md`
- [x] GitHub-safe code package generated:
  - `submission_package/PJ2_2026_code_package.zip`
- [x] Upload assets manifest generated:
  - `submission_package/upload_assets_manifest.md`
- [x] Upload assets organized:
  - `upload_assets/code_package`
  - `upload_assets/model_weights`

## Must Fill Before Submission

- [ ] Export `final_report.md` to PDF manually.
- [ ] Check exported PDF renders all figures correctly.
- [ ] Upload the exported PDF through elearning.

## Useful Paths

- Final Markdown report: `final_report.md`
- Markdown draft: `report_draft.md`
- Reproduce commands: `reproduce_commands.md`
- Submission asset manifest: `submission_manifest.md`
- GitHub-safe code package: `submission_package/PJ2_2026_code_package.zip`
- Upload assets manifest: `submission_package/upload_assets_manifest.md`
- Upload-ready directory: `upload_assets`
- Main result table: `codes/VGG_BatchNorm/reports/logs/main_task_e20_summary.md`
- Best model checkpoint: `codes/VGG_BatchNorm/reports/models/main_task_e20_vgg_a_bn_adamw_wd0.0001_lr0.001_best.pt`
- Dataset archive: `codes/VGG_BatchNorm/data/cifar-10-python.tar.gz`
- Main accuracy figure: `codes/VGG_BatchNorm/reports/figures/main_task_e20_test_accuracy_comparison.png`
- BN comparison figure: `codes/VGG_BatchNorm/reports/figures/bn_compare_e20_train_test.png`
- Loss landscape figure: `codes/VGG_BatchNorm/reports/figures/loss_landscape_e20_zoom_after100.png`
