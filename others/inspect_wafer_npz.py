"""加载并检查 MixedWM38 晶圆图数据集。"""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


DEFAULT_PATH = Path(__file__).resolve().parents[1] / "reference/archive/Wafer_Map_Datasets.npz"
DIE_CODES = {0: "空白位置", 1: "测试通过", 2: "测试失败"}
DEFECT_NAMES = (
    "中心缺陷", "环形缺陷", "边缘局部缺陷", "边缘环形缺陷",
    "局部缺陷", "近全片缺陷", "划痕", "随机缺陷",
)


def inspect_dataset(path, index):
    print(f"数据文件 = {path.resolve()}")
    archive = np.load(path, allow_pickle=False)
    if isinstance(archive, np.ndarray):
        raise ValueError("请提供包含 arr_0 和 arr_1 的 .npz 文件。")

    with archive:
        print(f"数据字段 = {archive.files}")
        missing = {"arr_0", "arr_1"}.difference(archive.files)
        if missing:
            raise ValueError(f"缺少字段 {'、'.join(sorted(missing))}。")
        maps = archive["arr_0"]
        labels = archive["arr_1"]

    print(f"arr_0（晶圆图） 形状 = {maps.shape}，数据类型 = {maps.dtype}")
    print(f"arr_1（缺陷标签） 形状 = {labels.shape}，数据类型 = {labels.dtype}")
    if maps.ndim != 3 or maps.shape[1:] != (52, 52):
        raise ValueError("arr_0 的形状应为 (N, 52, 52)。")
    if labels.shape != (len(maps), len(DEFECT_NAMES)):
        raise ValueError("arr_1 的形状应为 (N, 8)，且样本数应与 arr_0 一致。")
    if not 0 <= index < len(maps):
        raise ValueError(f"样本索引 {index} 超出范围，数据集共有 {len(maps):,} 条样本。")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("arr_1 的标签值只能为 0 或 1。")

    print(f"\n样本总数 = {len(maps):,}")
    print("像素值及出现次数")
    pixel_counts = Counter()
    # Count in batches to avoid sorting a copy of the full wafer array.
    for start in range(0, len(maps), 256):
        values, counts = np.unique(maps[start:start + 256], return_counts=True)
        pixel_counts.update(dict(zip(values.tolist(), counts.tolist())))
    for value, count in sorted(pixel_counts.items()):
        meaning = DIE_CODES.get(value, "文档未定义")
        print(f"  {value}（{meaning}） {count:,} 个")

    print("\n各标签列标记为 1 的样本数")
    for column, (name, count) in enumerate(zip(DEFECT_NAMES, labels.sum(axis=0)), start=2):
        print(f"  C{column} {name}  {int(count):,} 条")

    print(f"不同标签组合数 = {len(np.unique(labels, axis=0))}")
    defect_counts, sample_counts = np.unique(labels.sum(axis=1), return_counts=True)
    print("按每条样本的缺陷类型数统计")
    for defects, count in zip(defect_counts, sample_counts):
        print(f"  {int(defects)} 种缺陷  {count:,} 条样本")

    active_defects = [name for name, flag in zip(DEFECT_NAMES, labels[index]) if flag]
    print(f"\n样本索引 {index}（从 0 开始）")
    print(f"  标签 = {labels[index].tolist()}（{'、'.join(active_defects) or '正常'}）")
    print("  中心 8 × 8 像素")
    print(maps[index, 22:30, 22:30])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH, help=".npz 数据文件的路径")
    parser.add_argument("--index", type=int, default=0, help="要预览的样本索引，从 0 开始")
    args = parser.parse_args()
    try:
        inspect_dataset(args.path, args.index)
    except (OSError, ValueError, BadZipFile, EOFError) as error:
        parser.exit(1, f"检查失败。{error}\n")


if __name__ == "__main__":
    main()
