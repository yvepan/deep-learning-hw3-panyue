"""
Training and loss-landscape experiments for CIFAR-10 VGG models.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from data.loaders import get_cifar_loader, get_fake_cifar_loader
from models.vgg import (
    VGG_A,
    VGG_A_BatchNorm,
    VGG_A_BatchNorm_LeakyReLU,
    VGG_A_Dropout,
    VGG_A_Light,
    get_number_of_parameters,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = REPORTS_DIR / "models"
LOGS_DIR = REPORTS_DIR / "logs"


def ensure_dirs():
    for path in (DATA_DIR, FIGURES_DIR, MODELS_DIR, LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_random_seeds(seed_value=0, device=None):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device is not None and device.type == "cuda":
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_model(name):
    models = {
        "vgg_a": VGG_A,
        "vgg_a_bn": VGG_A_BatchNorm,
        "vgg_a_bn_leaky": VGG_A_BatchNorm_LeakyReLU,
        "vgg_a_dropout": VGG_A_Dropout,
        "vgg_a_light": VGG_A_Light,
    }
    if name not in models:
        raise ValueError(f"Unknown model: {name}")
    return models[name]()


def make_optimizer(args, model, lr):
    if args.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    if args.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=args.momentum, weight_decay=args.weight_decay)
    raise ValueError(f"Unknown optimizer: {args.optimizer}")


def get_accuracy(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.numel()
    return correct / total if total else 0.0


def evaluate(model, criterion, data_loader, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_items += y.size(0)
    avg_loss = total_loss / total_items if total_items else 0.0
    accuracy = total_correct / total_items if total_items else 0.0
    return avg_loss, accuracy


def get_last_linear_grad_norm(model):
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Linear) and module.weight.grad is not None:
            return module.weight.grad.detach().norm().item()
    return float("nan")


def train(model, optimizer, criterion, train_loader, val_loader, device, epochs_n=20,
          model_name="model", scheduler=None):
    model.to(device)
    history = []
    batch_losses = []
    grad_norms = []
    best_val_acc = 0.0
    best_model_path = MODELS_DIR / f"{model_name}_best.pt"
    final_model_path = MODELS_DIR / f"{model_name}_final.pt"

    for epoch in tqdm(range(1, epochs_n + 1), unit="epoch", desc=model_name):
        started = time.time()
        if scheduler is not None:
            scheduler.step()

        model.train()
        running_loss = 0.0
        running_correct = 0
        running_items = 0
        epoch_batch_losses = []
        epoch_grad_norms = []

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()

            epoch_batch_losses.append(loss.item())
            epoch_grad_norms.append(get_last_linear_grad_norm(model))

            optimizer.step()
            running_loss += loss.item() * y.size(0)
            running_correct += (logits.argmax(dim=1) == y).sum().item()
            running_items += y.size(0)

        train_loss = running_loss / running_items
        train_acc = running_correct / running_items
        val_loss, val_acc = evaluate(model, criterion, val_loader, device)
        elapsed = time.time() - started

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": val_acc,
                "model_name": model_name,
            }, best_model_path)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "epoch_seconds": elapsed,
        }
        history.append(record)
        batch_losses.append(epoch_batch_losses)
        grad_norms.append(epoch_grad_norms)

    torch.save({
        "epoch": epochs_n,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_accuracy": history[-1]["val_accuracy"],
        "model_name": model_name,
    }, final_model_path)

    return history, batch_losses, grad_norms, best_model_path, final_model_path


def save_history(history, model_name):
    path = LOGS_DIR / f"{model_name}_history.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    return path


def plot_history(history, model_name):
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_accuracy"] for row in history]
    val_acc = [row["val_accuracy"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_acc, label="train")
    axes[1].plot(epochs, val_acc, label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = FIGURES_DIR / f"{model_name}_history.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def flatten_loss_steps(loss_runs):
    flat_runs = []
    for losses in loss_runs:
        flat_runs.append([item for epoch_losses in losses for item in epoch_losses])
    min_len = min(len(run) for run in flat_runs)
    aligned = np.array([run[:min_len] for run in flat_runs])
    return aligned.min(axis=0), aligned.max(axis=0)


def plot_loss_landscape(loss_runs_by_model):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, loss_runs in loss_runs_by_model.items():
        min_curve, max_curve = flatten_loss_steps(loss_runs)
        steps = np.arange(len(min_curve))
        ax.plot(steps, min_curve, label=f"{label} min")
        ax.plot(steps, max_curve, label=f"{label} max")
        ax.fill_between(steps, min_curve, max_curve, alpha=0.18)
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = FIGURES_DIR / "loss_landscape.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def make_loaders(batch_size, num_workers, n_items, dataset):
    if dataset == "fake":
        train_loader = get_fake_cifar_loader(
            batch_size=batch_size,
            train=True,
            shuffle=True,
            num_workers=num_workers,
            n_items=n_items,
        )
        val_loader = get_fake_cifar_loader(
            batch_size=batch_size,
            train=False,
            shuffle=False,
            num_workers=num_workers,
            n_items=n_items,
        )
        return train_loader, val_loader

    train_loader = get_cifar_loader(
        root=DATA_DIR,
        batch_size=batch_size,
        train=True,
        shuffle=True,
        num_workers=num_workers,
        n_items=n_items,
    )
    val_loader = get_cifar_loader(
        root=DATA_DIR,
        batch_size=batch_size,
        train=False,
        shuffle=False,
        num_workers=num_workers,
        n_items=n_items,
    )
    return train_loader, val_loader


def run_single_experiment(args, model_name, lr):
    device = get_device()
    set_random_seeds(args.seed, device)
    train_loader, val_loader = make_loaders(args.batch_size, args.num_workers, args.n_items, args.dataset)

    model = make_model(model_name)
    wd_suffix = f"_wd{args.weight_decay:g}" if args.weight_decay else ""
    opt_suffix = f"_{args.optimizer}{wd_suffix}"
    run_name = f"{args.tag}_{model_name}{opt_suffix}_lr{lr:g}" if args.tag else f"{model_name}{opt_suffix}_lr{lr:g}"
    optimizer = make_optimizer(args, model, lr)
    criterion = nn.CrossEntropyLoss()

    history, batch_losses, grad_norms, best_model_path, final_model_path = train(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs_n=args.epochs,
        model_name=run_name,
    )
    history_path = save_history(history, run_name)
    figure_path = plot_history(history, run_name)
    grad_path = LOGS_DIR / f"{run_name}_grad_norms.json"
    loss_path = LOGS_DIR / f"{run_name}_batch_losses.json"
    grad_path.write_text(json.dumps(grad_norms), encoding="utf-8")
    loss_path.write_text(json.dumps(batch_losses), encoding="utf-8")

    return {
        "model": model_name,
        "lr": lr,
        "optimizer": args.optimizer,
        "weight_decay": args.weight_decay,
        "parameters": get_number_of_parameters(model),
        "best_val_accuracy": max(row["val_accuracy"] for row in history),
        "last_train_loss": history[-1]["train_loss"],
        "last_val_loss": history[-1]["val_loss"],
        "history_path": str(history_path),
        "figure_path": str(figure_path),
        "best_model_path": str(best_model_path),
        "final_model_path": str(final_model_path),
        "losses": batch_losses,
    }


def run_smoke(args):
    results = []
    for model_name in ("vgg_a", "vgg_a_bn"):
        results.append(run_single_experiment(args, model_name, args.lr))
    summary_name = f"{args.tag}_smoke_summary.json" if args.tag else "smoke_summary.json"
    summary_path = LOGS_DIR / summary_name
    summary_path.write_text(json.dumps([{k: v for k, v in r.items() if k != "losses"} for r in results], indent=2),
                            encoding="utf-8")
    return results


def run_train(args):
    return [run_single_experiment(args, args.model, args.lr)]


def run_loss_landscape(args):
    loss_runs_by_model = {"VGG-A": [], "VGG-A-BN": []}
    results = []
    for model_name, label in (("vgg_a", "VGG-A"), ("vgg_a_bn", "VGG-A-BN")):
        for lr in args.learning_rates:
            result = run_single_experiment(args, model_name, lr)
            results.append(result)
            loss_runs_by_model[label].append(result["losses"])
    figure_path = plot_loss_landscape(loss_runs_by_model)
    summary_name = f"{args.tag}_loss_landscape_summary.json" if args.tag else "loss_landscape_summary.json"
    summary_path = LOGS_DIR / summary_name
    summary_path.write_text(json.dumps([{k: v for k, v in r.items() if k != "losses"} for r in results], indent=2),
                            encoding="utf-8")
    print(f"Loss landscape figure: {figure_path}")
    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "train", "loss-landscape"], default="smoke")
    parser.add_argument("--dataset", choices=["fake", "cifar10"], default="fake")
    parser.add_argument(
        "--model",
        choices=["vgg_a", "vgg_a_bn", "vgg_a_bn_leaky", "vgg_a_dropout", "vgg_a_light"],
        default="vgg_a",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--n-items", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3, 2e-3, 1e-4, 5e-4])
    parser.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adam")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--tag", default="", help="Prefix for saved logs, figures, and checkpoints.")
    return parser.parse_args()


def main():
    ensure_dirs()
    args = parse_args()
    device = get_device()
    print(f"Base dir: {BASE_DIR}")
    print(f"Data dir: {DATA_DIR}")
    print(f"Reports dir: {REPORTS_DIR}")
    print(f"Dataset: {args.dataset}")
    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if args.mode == "smoke":
        results = run_smoke(args)
    elif args.mode == "train":
        results = run_train(args)
    else:
        results = run_loss_landscape(args)

    print(json.dumps([{k: v for k, v in r.items() if k != "losses"} for r in results], indent=2))


if __name__ == "__main__":
    main()
