"""用 PyTorch 复刻 WaferMap 的五层可变形卷积网络。

参考 https://github.com/Junliangwangdhu/WaferMap 的 trian_mutil_label.py、
layers_train.py 和 deform_conv.py。
"""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from train_baseline_cnn import DATA_DIR, DEFECT_NAMES, run_training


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
    """接受单通道 0/1/2 晶圆图或项目的三通道独热 Tensor，输出 8 维 logits。"""

    channels = (1, 32, 64, 128, 256, 128)
    strides = (2, 2, 2, 1, 2)

    def __init__(self):
        super().__init__()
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
        if images.shape[1] == 3:
            images = images[:, 1:2] + 2 * images[:, 2:3]
        return self.classifier(self.pool(self.blocks(images)).flatten(1))


def train(args, *, patience=None, min_delta=0.0):
    def make_optimizer(parameters):
        optimizer = torch.optim.SGD(parameters, lr=args.learning_rate, momentum=args.momentum, nesterov=True)
        # Keras 旧版 decay 是按更新步数衰减学习率。
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (1 + args.lr_decay * step))
        return optimizer, scheduler

    config = {
        "model": "WaferDeformableCNN",
        "optimizer": "SGD",
        "momentum": args.momentum,
        "nesterov": True,
        "lr_decay_per_step": args.lr_decay,
    }
    run_training(args, WaferDeformableCNN, make_optimizer, config, patience=patience, min_delta=min_delta)


def make_parser(description=__doc__, default_checkpoint=DATA_DIR / "wafer_deformable_cnn.pt"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--tensors", type=Path, default=DATA_DIR / "wafer_tensors.pt", help="预处理后的 Tensor 文件")
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint, help="最佳模型保存路径")
    parser.add_argument("--epochs", type=int, default=80, help="训练轮数，默认 %(default)s")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小，默认 %(default)s")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="初始学习率，默认 %(default)s")
    parser.add_argument("--momentum", type=float, default=0.9, help="Nesterov SGD 动量，默认 %(default)s")
    parser.add_argument("--lr-decay", type=float, default=1e-6, help="逐步逆时间学习率衰减系数，默认 %(default)s")
    parser.add_argument("--seed", type=int, default=10, help="训练随机种子，默认 %(default)s")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="设备，默认优先使用 CUDA")
    return parser


def parse_training_args(parser):
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 <= args.seed < 2**63:
        parser.error("训练轮数和批大小必须为正整数，种子须在 [0, 2**63) 内。")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("学习率须为有限正数。")
    if not 0 < args.momentum < 1 or not math.isfinite(args.lr_decay) or args.lr_decay < 0:
        parser.error("动量须在 (0, 1) 内，学习率衰减系数须为有限非负数。")
    return args


def main():
    parser = make_parser()
    parser.add_argument("--patience", type=int, default=10, help="触发早停前允许的连续未改善轮数，默认 %(default)s")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="重置早停计数所需超过的 F1 增幅，默认 %(default)s")
    args = parse_training_args(parser)
    try:
        train(args, patience=args.patience, min_delta=args.min_delta)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"训练失败。{error}\n")


if __name__ == "__main__":
    main()
