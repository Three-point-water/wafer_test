"""训练和评估 MixedWM38 的多标签 BaselineCNN。"""

import argparse
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from preprocess_wafer_dataset import DEFECT_NAMES


DATA_DIR = Path(__file__).resolve().parent / "data"
SPLITS = ("train", "val", "test")


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(32, len(DEFECT_NAMES))

    def forward(self, images):
        return self.classifier(self.features(images).flatten(1))


def make_loaders(path, batch_size, device, seed):
    bundle = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    images, labels = bundle["images"], bundle["labels"]
    if images.ndim != 4 or images.shape[1:] != (3, 52, 52) or images.dtype != torch.uint8:
        raise ValueError("images 应为形状 (N, 3, 52, 52) 的 uint8 Tensor。")
    if labels.shape != (len(images), len(DEFECT_NAMES)) or labels.dtype != torch.float32:
        raise ValueError("labels 应为形状 (N, 8) 的 float32 Tensor。")
    if not ((labels == 0) | (labels == 1)).all().item():
        raise ValueError("labels 的取值只能为 0 或 1。")

    splits = {name: bundle["splits"][name] for name in SPLITS}
    if any(rows.ndim != 1 or rows.dtype != torch.int64 or not rows.numel() for rows in splits.values()):
        raise ValueError("train、val、test 须为非空的一维 int64 索引。")
    all_rows = torch.cat(tuple(splits.values()))
    if not torch.equal(all_rows.sort().values, torch.arange(len(images))):
        raise ValueError("三个子集的索引必须互不重叠，并恰好覆盖全部样本。")

    dataset = TensorDataset(images, labels)
    generator = torch.Generator().manual_seed(seed)
    return {
        name: DataLoader(Subset(dataset, rows.tolist()), batch_size=batch_size,
                         shuffle=name == "train", generator=generator if name == "train" else None,
                         pin_memory=device.type == "cuda")
        for name, rows in splits.items()
    }


def train_epoch(model, loader, criterion, optimizer, device, scheduler=None):
    model.train()
    total_loss = torch.zeros((), device=device)
    for images, labels in loader:
        images = images.to(device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.detach() * len(labels)
    return total_loss.item() / len(loader.dataset)


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = torch.zeros((), device=device)
    true_positive = torch.zeros(len(DEFECT_NAMES), dtype=torch.int64, device=device)
    predicted_positive = torch.zeros_like(true_positive)
    support = torch.zeros_like(true_positive)
    exact_matches = torch.zeros((), dtype=torch.int64, device=device)
    for images, labels in loader:
        images = images.to(device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss += criterion(logits, labels) * len(labels)
        predicted = logits >= 0  # sigmoid(logit) >= 0.5
        actual = labels == 1
        true_positive += (predicted & actual).sum(dim=0)
        predicted_positive += predicted.sum(dim=0)
        support += actual.sum(dim=0)
        exact_matches += (predicted == actual).all(dim=1).sum()

    f1 = 2 * true_positive / (predicted_positive + support).clamp_min(1)
    return {
        "loss": total_loss.item() / len(loader.dataset),
        "macro_f1": f1.mean().item(),
        "exact_match": exact_matches.item() / len(loader.dataset),
        "f1": f1.tolist(),
        "recall": (true_positive / support.clamp_min(1)).tolist(),
        "support": support.tolist(),
    }


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            torch.save(checkpoint, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_training(args, model_factory, optimizer_factory, extra_config=None, *, patience=None, min_delta=0.0):
    if args.tensors.resolve() == args.checkpoint.resolve():
        raise ValueError("检查点路径必须与输入 Tensor 文件不同。")
    if patience is not None and (patience < 1 or not math.isfinite(min_delta) or min_delta < 0):
        raise ValueError("--patience 必须为正整数，--min-delta 必须为有限非负数。")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 环境无法使用 CUDA。")

    loaders = make_loaders(args.tensors, args.batch_size, device, args.seed)
    model = model_factory().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer, scheduler = optimizer_factory(model.parameters())
    history = []
    best_score = (-1.0, float("-inf"))
    best_epoch, best_state = 0, None
    reference_f1 = float("-inf")
    epochs_without_improvement = 0

    print(f"设备 = {device}，随机种子 = {args.seed}，训练轮数 = {args.epochs}，批大小 = {args.batch_size}")
    print("样本数 " + "，".join(f"{name} = {len(loader.dataset):,}" for name, loader in loaders.items()), flush=True)
    if patience is not None:
        print(f"早停监控验证宏平均 F1，耐心轮数 = {patience}，最小改善量 = {min_delta:g}", flush=True)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], criterion, optimizer, device, scheduler)
        val = evaluate(model, loaders["val"], criterion, device)
        history.append({"epoch": epoch, "train_loss": loss, "val": val})
        score = (val["macro_f1"], -val["loss"])
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(f"第 {epoch:02d} 轮  训练损失 {loss:.4f}  验证损失 {val['loss']:.4f}  "
              f"验证宏平均 F1 {val['macro_f1']:.4f}  验证完全匹配率 {val['exact_match']:.2%}", flush=True)
        if patience is not None:
            # 以最近一次达到最小改善要求的 F1 为参考，小幅改善可以累积。
            if val["macro_f1"] > reference_f1 + min_delta:
                reference_f1 = val["macro_f1"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience and epoch < args.epochs:
                print(f"第 {epoch} 轮触发早停，验证宏平均 F1 已连续 {patience} 轮未达到改善要求。", flush=True)
                break

    model.load_state_dict(best_state)
    test = evaluate(model, loaders["test"], criterion, device)
    checkpoint = {
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "history": history,
        "test": test,
        "config": {
            "tensors": str(args.tensors.resolve()), "seed": args.seed, "epochs": args.epochs,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "probability_threshold": 0.5, "device": str(device), "torch_version": str(torch.__version__),
            **(extra_config or {}),
        },
    }
    if patience is not None:
        checkpoint["early_stopping"] = {
            "monitor": "val_macro_f1",
            "patience": patience,
            "min_delta": min_delta,
            "epochs_completed": len(history),
            "stopped_early": len(history) < args.epochs,
        }
    save_checkpoint(args.checkpoint, checkpoint)
    print(f"\n最佳验证检查点为第 {best_epoch} 轮")
    print(f"测试损失 {test['loss']:.4f}  测试宏平均 F1 {test['macro_f1']:.4f}  "
          f"测试完全匹配率 {test['exact_match']:.2%}")
    for column, (name, recall, f1, count) in enumerate(
            zip(DEFECT_NAMES, test["recall"], test["f1"], test["support"]), start=2):
        print(f"  C{column} {name}  召回率 {recall:.2%}  F1 {f1:.4f}  正例 {count:,} 条")
    print(f"检查点 = {args.checkpoint.resolve()}")


def train(args):
    def make_optimizer(parameters):
        return torch.optim.Adam(parameters, lr=args.learning_rate), None

    run_training(args, BaselineCNN, make_optimizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensors", type=Path, default=DATA_DIR / "wafer_tensors.pt", help="预处理生成的 Tensor 文件")
    parser.add_argument("--checkpoint", type=Path, default=DATA_DIR / "baseline_cnn.pt", help="保存最佳模型和评估结果的路径")
    parser.add_argument("--epochs", type=int, default=40, help="训练轮数，默认 %(default)s")
    parser.add_argument("--batch-size", type=int, default=128, help="批大小，默认为 128")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam 学习率，默认为 0.001")
    parser.add_argument("--seed", type=int, default=10, help="训练随机种子，默认为 10")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="训练设备，默认优先使用 CUDA")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 <= args.seed < 2**63:
        parser.error("训练轮数和批大小必须为正整数，种子须在 [0, 2**63) 内。")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("学习率须为有限正数。")
    try:
        train(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"训练失败。{error}\n")


if __name__ == "__main__":
    main()
