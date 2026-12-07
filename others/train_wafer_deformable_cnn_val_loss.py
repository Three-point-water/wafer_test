"""使用验证集损失作为早停指标训练 WaferDeformableCNN。"""

import math
import os
import sys
from pathlib import Path

import torch
from torch import nn

# 支持在项目根目录或 IDE 中以文件路径直接运行。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from others.train_wafer_deformable_cnn import (
    DATA_DIR,
    DEFECT_NAMES,
    WaferDeformableCNN,
    evaluate,
    make_loaders,
    make_parser,
    parse_training_args,
    save_checkpoint,
    train_epoch,
)


def train(args):
    patience, min_delta = args.patience, args.min_delta
    if args.tensors.resolve() == args.checkpoint.resolve():
        raise ValueError("检查点路径必须与输入 Tensor 文件不同。")
    if patience < 1 or not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("--patience 必须为正整数，--min-delta 必须为有限非负数。")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 环境无法使用 CUDA。")

    loaders = make_loaders(args.tensors, args.batch_size, device, args.seed)
    model = WaferDeformableCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum, nesterov=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (1 + args.lr_decay * step))
    history = []
    best_score = (-1.0, float("-inf"))
    best_epoch, best_state = 0, None
    reference_loss = float("inf")
    epochs_without_improvement = 0

    print(f"设备 = {device}，随机种子 = {args.seed}，训练轮数 = {args.epochs}，批大小 = {args.batch_size}")
    print("样本数 " + "，".join(f"{name} = {len(loader.dataset):,}" for name, loader in loaders.items()), flush=True)
    print(f"学习率 = {optimizer.param_groups[0]['lr']}", flush=True)
    print(f"早停监控验证损失，耐心轮数 = {patience}，最小改善量 = {min_delta:g}", flush=True)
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

        # 以最近一次达到最小改善要求的验证损失为参考，小幅改善可以累积。
        if val["loss"] < reference_loss - min_delta:
            reference_loss = val["loss"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience and epoch < args.epochs:
            print(f"第 {epoch} 轮触发早停，验证损失已连续 {patience} 轮未达到改善要求。", flush=True)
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
            "model": "WaferDeformableCNN",
            "optimizer": "SGD",
            "momentum": args.momentum,
            "nesterov": True,
            "lr_decay_per_step": args.lr_decay,
        },
        "early_stopping": {
            "monitor": "val_loss",
            "patience": patience,
            "min_delta": min_delta,
            "epochs_completed": len(history),
            "stopped_early": len(history) < args.epochs,
        },
    }
    save_checkpoint(args.checkpoint, checkpoint)
    print(f"\n最佳验证检查点为第 {best_epoch} 轮")
    print(f"测试损失 {test['loss']:.4f}  测试宏平均 F1 {test['macro_f1']:.4f}  "
          f"测试完全匹配率 {test['exact_match']:.2%}")
    for column, (name, recall, f1, count) in enumerate(
            zip(DEFECT_NAMES, test["recall"], test["f1"], test["support"]), start=2):
        print(f"  C{column} {name}  召回率 {recall:.2%}  F1 {f1:.4f}  正例 {count:,} 条")
    print(f"检查点 = {args.checkpoint.resolve()}")


def main():
    parser = make_parser(
        description=__doc__,
        default_checkpoint=DATA_DIR / "wafer_deformable_cnn_val_loss.pt",
    )
    parser.add_argument("--patience", type=int, default=10, help="触发早停前允许的连续未改善轮数，默认 %(default)s")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="重置早停计数所需超过的验证损失降幅，默认 %(default)s")
    args = parse_training_args(parser)
    try:
        train(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"训练失败。{error}\n")


if __name__ == "__main__":
    main()
