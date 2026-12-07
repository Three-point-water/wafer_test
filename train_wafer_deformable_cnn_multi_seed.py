"""在固定切分上训练三个种子的 WaferDeformableCNN，汇总测试指标。

模型结构参考 WaferMap 的 trian_mutil_label.py、layers_train.py 和 deform_conv.py。
"""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile, mkdtemp

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset


DATA_DIR = Path(__file__).resolve().parent / "data"
SPLITS = ("train", "val", "test")
DEFECT_NAMES = (
    "中心缺陷", "环形缺陷", "边缘局部缺陷", "边缘环形缺陷",
    "局部缺陷", "近全片缺陷", "划痕", "随机缺陷",
)


def resample_channels(features, offset_maps):
    """按照原仓库的 NCHW 排列，将各通道的特征图作双线性重采样。"""
    batch, channels, height, width = features.shape
    # 保留原仓库先转置到 NCHW 再 reshape 的顺序。
    offsets = offset_maps.reshape(batch * channels, height, width, 2)
    row_offset, col_offset = offsets.unbind(dim=-1)
    row_grid = torch.arange(height, device=features.device, dtype=offsets.dtype)[:, None]
    col_grid = torch.arange(width, device=features.device, dtype=offsets.dtype)
    rows = (row_offset + row_grid).clamp(0, height - 1)
    cols = (col_offset + col_grid).clamp(0, width - 1)

    row_floor, col_floor = rows.floor(), cols.floor()
    top, bottom = row_floor.long() * width, rows.ceil().long() * width
    left, right = col_floor.long(), cols.ceil().long()
    corners = torch.stack((top + left, bottom + left, top + right, bottom + right), dim=1)
    sampled = features.reshape(batch * channels, -1).gather(1, corners.flatten(1))
    top_left, bottom_left, top_right, bottom_right = sampled.reshape(
        batch * channels, 4, height, width
    ).unbind(dim=1)
    row_fraction, col_fraction = rows - row_floor, cols - col_floor
    left_value = torch.lerp(top_left, bottom_left, row_fraction)
    right_value = torch.lerp(top_right, bottom_right, row_fraction)
    return torch.lerp(left_value, right_value, col_fraction).reshape_as(features)


class DeformableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.stride = stride
        self.offset = nn.Conv2d(in_channels, 2 * in_channels, 3, padding=1, bias=False)
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=stride)
        # Keras 的 BN momentum 对应 PyTorch 中的新批次权重 1 - momentum。
        self.norm = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.01)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, features):
        warped = resample_channels(features, self.offset(features))
        height, width = warped.shape[-2:]
        # TensorFlow SAME 对偶数尺寸、步幅 2 的输入只补下侧和右侧。
        pad_h = 2 - (height - 1) % self.stride
        pad_w = 2 - (width - 1) % self.stride
        warped = F.pad(warped, (pad_w // 2, (pad_w + 1) // 2,
                                pad_h // 2, (pad_h + 1) // 2))
        return F.relu(self.norm(self.conv(warped)))


class WaferDeformableCNN(nn.Module):
    """使用单通道 0/1/2 或三通道独热晶圆图，输出 8 维 logits。"""

    channels = (1, 32, 64, 128, 256, 128)
    strides = (2, 2, 2, 1, 2)

    def __init__(self, *, input_channels=1):
        super().__init__()
        if input_channels not in (1, 3):
            raise ValueError("input_channels 必须为 1 或 3。")
        self.channels = (input_channels, *self.channels[1:])
        self.blocks = nn.Sequential(*(
            DeformableBlock(in_channels, out_channels, stride)
            for in_channels, out_channels, stride in zip(self.channels, self.channels[1:], self.strides)
        ))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(self.channels[-1], len(DEFECT_NAMES))
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] not in (1, 3):
            raise ValueError("输入应为 NCHW 格式的单通道晶圆图或三通道独热编码。")
        images = images.to(dtype=self.classifier.weight.dtype)
        if self.channels[0] == 1 and images.shape[1] == 3:
            images = images[:, 1:2] + 2 * images[:, 2:3]
        elif images.shape[1] != self.channels[0]:
            raise ValueError("三通道模型需要三通道独热编码输入。")
        return self.classifier(self.pool(self.blocks(images)).flatten(1))


def load_subsets(path):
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
    return {name: Subset(dataset, rows.tolist()) for name, rows in splits.items()}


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


def print_test_metrics(test, prefix="测试"):
    print(f"{prefix}损失 {test['loss']:.4f}  {prefix}宏平均 F1 {test['macro_f1']:.4f}  "
          f"{prefix}完全匹配率 {test['exact_match']:.2%}")
    for column, (name, recall, f1, count) in enumerate(
            zip(DEFECT_NAMES, test["recall"], test["f1"], test["support"]), start=2):
        print(f"  C{column} {name}  召回率 {recall:.2%}  F1 {f1:.4f}  正例 {count:,} 条")


def run_training(args, subsets, seed, checkpoint_path, device, *, input_channels=1):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        name: DataLoader(subset, batch_size=args.batch_size, shuffle=name == "train",
                         generator=generator if name == "train" else None, pin_memory=device.type == "cuda")
        for name, subset in subsets.items()
    }
    model = WaferDeformableCNN(input_channels=input_channels).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum, nesterov=True)
    # Keras 旧版 decay 是按更新步数衰减学习率。
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (1 + args.lr_decay * step))
    history = []
    best_score = (-1.0, float("-inf"))
    best_epoch, best_state = 0, None
    reference_f1 = float("-inf")
    epochs_without_improvement = 0

    print(f"设备 = {device}，随机种子 = {seed}，训练轮数 = {args.epochs}，批大小 = {args.batch_size}")
    print("样本数 " + "，".join(f"{name} = {len(loader.dataset):,}" for name, loader in loaders.items()), flush=True)
    print(f"学习率 = {optimizer.param_groups[0]['lr']}", flush=True)
    print(f"早停监控验证宏平均 F1，连续未改善轮数上限 = {args.patience}，"
          f"最小改善量 = {args.min_delta:g}", flush=True)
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

        # 以最近一次达到最小改善要求的 F1 为参考，小幅改善可以累积。
        if val["macro_f1"] > reference_f1 + args.min_delta:
            reference_f1 = val["macro_f1"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.patience and epoch < args.epochs:
            print(f"第 {epoch} 轮触发早停，验证宏平均 F1 已连续 {args.patience} 轮未达到改善要求。", flush=True)
            break

    model.load_state_dict(best_state)
    test = evaluate(model, loaders["test"], criterion, device)
    early_stopping = {
        "monitor": "val_macro_f1",
        "patience": args.patience,
        "min_delta": args.min_delta,
        "epochs_completed": len(history),
        "stopped_early": len(history) < args.epochs,
    }
    checkpoint = {
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "history": history,
        "test": test,
        "config": {
            "tensors": str(args.tensors.resolve()), "seed": seed, "epochs": args.epochs,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "probability_threshold": 0.5, "device": str(device), "torch_version": str(torch.__version__),
            "model": "WaferDeformableCNN",
            "input_channels": input_channels,
            "optimizer": "SGD",
            "momentum": args.momentum,
            "nesterov": True,
            "lr_decay_per_step": args.lr_decay,
        },
        "early_stopping": early_stopping,
    }
    save_checkpoint(checkpoint_path, checkpoint)
    print(f"\n最佳验证检查点为第 {best_epoch} 轮")
    print_test_metrics(test)
    print(f"检查点 = {checkpoint_path.resolve()}", flush=True)
    return {
        "seed": seed,
        "checkpoint": checkpoint_path.name,
        "best_epoch": best_epoch,
        "early_stopping": early_stopping,
        "test": test,
    }


def mean_test_metrics(runs):
    tests = [run["test"] for run in runs]
    return {
        "loss": fmean(test["loss"] for test in tests),
        "macro_f1": fmean(test["macro_f1"] for test in tests),
        "exact_match": fmean(test["exact_match"] for test in tests),
        "f1": [fmean(values) for values in zip(*(test["f1"] for test in tests))],
        "recall": [fmean(values) for values in zip(*(test["recall"] for test in tests))],
        # 所有训练使用同一测试集，正例数相同。
        "support": tests[0]["support"],
    }


def run_experiment(args, *, input_channels=1):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 环境无法使用 CUDA。")
    device = torch.device(device_name)

    subsets = load_subsets(args.tensors)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run_", dir=args.output_dir))
    print(f"本次运行输出目录 = {run_dir.resolve()}", flush=True)
    runs = []
    for number, seed in enumerate(args.seeds, start=1):
        print(f"\n开始第 {number}/{len(args.seeds)} 组训练，随机种子 = {seed}", flush=True)
        checkpoint_path = run_dir / f"seed_{seed}.pt"
        runs.append(run_training(args, subsets, seed, checkpoint_path, device, input_channels=input_channels))

    mean_test = mean_test_metrics(runs)
    summary = {
        "tensors": str(args.tensors.resolve()),
        "input_channels": input_channels,
        "seeds": list(args.seeds),
        "runs": runs,
        "mean_test": mean_test,
    }
    summary_path = run_dir / "summary.json"
    pending = run_dir / "summary.json.tmp"
    try:
        pending.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(summary_path)
    finally:
        pending.unlink(missing_ok=True)

    print(f"\n{len(runs)} 组随机种子的测试指标均值")
    print_test_metrics(mean_test, prefix="平均测试")
    print(f"汇总报告 = {summary_path.resolve()}", flush=True)


def main(
    *,
    input_channels=1,
    description=__doc__,
    default_output_dir=DATA_DIR / "wafer_deformable_cnn_multi_seed",
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--tensors", type=Path, default=DATA_DIR / "wafer_tensors.pt", help="预处理后的 Tensor 文件")
    parser.add_argument("--output-dir", type=Path, default=default_output_dir,
                        help="实验输出目录，每次运行在其中创建自己的子目录")
    parser.add_argument("--epochs", type=int, default=200, help="每组最大训练轮数，默认 %(default)s")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小，默认 %(default)s")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="初始学习率，默认 %(default)s")
    parser.add_argument("--momentum", type=float, default=0.9, help="Nesterov SGD 动量，默认 %(default)s")
    parser.add_argument("--lr-decay", type=float, default=1e-6, help="逐步逆时间学习率衰减系数，默认 %(default)s")
    parser.add_argument("--seeds", type=int, nargs=3, default=(10, 20, 30), metavar="SEED",
                        help="三个不同的训练随机种子，默认 10 20 30")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="设备，默认优先使用 CUDA")
    parser.add_argument("--patience", type=int, default=10, help="触发早停前允许的连续未改善轮数，默认 %(default)s")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="重置早停计数所需超过的 F1 增幅，默认 %(default)s")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("训练轮数和批大小须为正整数。")
    if len(set(args.seeds)) != 3 or not all(0 <= seed < 2**63 for seed in args.seeds):
        parser.error("--seeds 须为三个不同的整数，且均在 [0, 2**63) 内。")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("学习率须为有限正数。")
    if not 0 < args.momentum < 1 or not math.isfinite(args.lr_decay) or args.lr_decay < 0:
        parser.error("动量须在 (0, 1) 内，学习率衰减系数须为有限非负数。")
    if args.patience < 1 or not math.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("--patience 必须为正整数，--min-delta 必须为有限非负数。")
    try:
        run_experiment(args, input_channels=input_channels)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"训练失败。{error}\n")


if __name__ == "__main__":
    main()
