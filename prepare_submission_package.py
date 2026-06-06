"""
Prepare a GitHub-friendly source package for this project.

The script only reads files under the PJ2_2026 project directory and writes
outputs under PJ2_2026/submission_package. It excludes local environments,
datasets, checkpoints, and noisy/raw generated files.
"""
from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "submission_package"
CODE_ZIP = OUTPUT_DIR / "PJ2_2026_code_package.zip"
UPLOAD_MANIFEST = OUTPUT_DIR / "upload_assets_manifest.md"


EXCLUDE_DIRS = {
    ".venv",
    "__pycache__",
    "cifar-10-batches-py",
    "submission_package",
    "upload_assets",
}

EXCLUDE_SUFFIXES = {
    ".pyc",
    ".pt",
    ".aux",
    ".log",
    ".out",
    ".toc",
    ".fls",
    ".fdb_latexmk",
    ".synctex.gz",
    ".pdf",
    ".lyx",
}

EXCLUDE_FILENAMES = {
    ".DS_Store",
    "Thumbs.db",
    "cifar-10-python.tar.gz",
    "submission_manifest.md",
}


def should_include(path: Path) -> bool:
    relative = path.relative_to(PROJECT_DIR)
    if any(part in EXCLUDE_DIRS for part in relative.parts):
        return False
    if path.name in EXCLUDE_FILENAMES:
        return False
    if any(str(path).endswith(suffix) for suffix in EXCLUDE_SUFFIXES):
        return False
    if path.name.endswith("_batch_losses.json") or path.name.endswith("_grad_norms.json"):
        return False
    return path.is_file()


def create_code_zip() -> list[str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    included: list[str] = []
    with ZipFile(CODE_ZIP, "w", compression=ZIP_DEFLATED) as zf:
        for path in sorted(PROJECT_DIR.rglob("*")):
            if not should_include(path):
                continue
            arcname = path.relative_to(PROJECT_DIR).as_posix()
            zf.write(path, arcname)
            included.append(arcname)
    return included


def create_upload_manifest() -> None:
    lines = [
        "# Upload Assets Manifest",
        "",
        "Use these links/files when exporting `final_report.md` to PDF.",
        "",
        "## Dataset",
        "",
        "- Official CIFAR-10 link: https://www.cs.toronto.edu/~kriz/cifar.html",
        "- The dataset is public, so the local archive does not need to be uploaded.",
        "",
        "## Best Model Weights",
        "",
        "- `upload_assets/model_weights/main_task_e20_vgg_a_bn_adamw_wd0.0001_lr0.001_best.pt`",
        "- Link: https://drive.google.com/file/d/1Gh_bEtDAmElkHc-Qng4YfUCrpLybf1w0/view?usp=drive_link",
        "- Size: 117,200,759 bytes",
        "- SHA256: `D3CB8E7389CACA21E43C604DCF5616A0BC68F1D0A718A9ACCF725AB5E2409DF7`",
        "",
        "## Code Package",
        "",
        "- `upload_assets/code_package/PJ2_2026_code_package.zip`",
        "- GitHub: https://github.com/yvepan/deep-learning-hw3-panyue",
        "- This package excludes `.venv`, CIFAR-10 data, model checkpoints, raw batch logs, and LaTeX build artifacts.",
    ]
    UPLOAD_MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    included = create_code_zip()
    create_upload_manifest()
    print(f"Created: {CODE_ZIP}")
    print(f"Included files: {len(included)}")
    print(f"Created: {UPLOAD_MANIFEST}")


if __name__ == "__main__":
    main()
