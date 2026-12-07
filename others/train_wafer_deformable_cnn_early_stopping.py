"""使用验证集宏平均 F1 早停训练 WaferDeformableCNN。"""

from pathlib import Path
import sys

# 支持在项目根目录或 IDE 中以文件路径直接运行。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from others.train_wafer_deformable_cnn import DATA_DIR, make_parser, parse_training_args, train


def main():
    parser = make_parser(
        description=__doc__,
        default_checkpoint=DATA_DIR / "wafer_deformable_cnn_early_stopping.pt",
    )
    parser.add_argument("--patience", type=int, default=10, help="触发早停前允许的连续未改善轮数，默认 %(default)s")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="重置早停计数所需超过的 F1 增幅，默认 %(default)s")
    args = parse_training_args(parser)
    try:
        train(args, patience=args.patience, min_delta=args.min_delta)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"训练失败。{error}\n")


if __name__ == "__main__":
    main()
