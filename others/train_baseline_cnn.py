"""训练和评估 MixedWM38 的多标签 BaselineCNN。"""

import argparse
import math
import sys
from pathlib import Path

import torch
from torch import nn

# 支持在项目根目录或 IDE 中以文件路径直接运行。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess_wafer_dataset import DEFECT_NAMES
from others.train_wafer_deformable_cnn import DATA_DIR, run_training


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
