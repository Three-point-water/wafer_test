"""将清洗后的晶圆图编码为 PyTorch Tensor，并按标签组合进行 8∶1∶1 划分。"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import torch

if __package__:
    from .audit_wafer_npz import SPLIT_NAMES, open_npz, validate_dataset
    from .clean_wafer_npz import DEFAULT_OUTPUT, find_pixel_anomalies, validate_labels
    from .inspect_wafer_npz import DEFECT_NAMES
else:
    from audit_wafer_npz import SPLIT_NAMES, open_npz, validate_dataset
    from clean_wafer_npz import DEFAULT_OUTPUT, find_pixel_anomalies, validate_labels
    from inspect_wafer_npz import DEFECT_NAMES


def allocate_quota(counts, size):
    """按最大余数法分配固定总量。"""
    quota, remainders = np.divmod(counts * size, counts.sum())
    remaining = size - quota.sum()
    order = np.argsort(-remainders, kind="stable")
    quota[order[:remaining]] += 1
    return quota


def stratified_split(labels, seed):
    if len(labels) < 3:
        raise ValueError("划分三个非空集合至少需要三条样本。")

    # 完整多标签向量相同的样本属于同一层。基本缺陷的数量由这些层相加得到。
    _, membership, counts = np.unique(labels, axis=0, return_inverse=True, return_counts=True)
    train_size = min((8 * len(labels) + 5) // 10, len(labels) - 2)
    train_quota = allocate_quota(counts, train_size)
    remaining = counts - train_quota
    val_quota = allocate_quota(remaining, (remaining.sum() + 1) // 2)

    rng = np.random.default_rng(seed)
    parts = {name: [] for name in SPLIT_NAMES}
    for group, (train_count, val_count) in enumerate(zip(train_quota, val_quota)):
        rows = rng.permutation(np.flatnonzero(membership == group))
        val_end = train_count + val_count
        parts["train"].append(rows[:train_count])
        parts["val"].append(rows[train_count:val_end])
        parts["test"].append(rows[val_end:])
    return {name: rng.permutation(np.concatenate(chunks)).astype(np.int64)
            for name, chunks in parts.items()}


def encode_images(maps):
    images = np.empty((len(maps), 3, *maps.shape[1:]), dtype=np.uint8)
    for channel in range(3):
        np.equal(maps, channel, out=images[:, channel])
    return torch.from_numpy(images)


def print_distribution(labels, splits):
    print("\n各集合的样本数和标签组合数")
    for name, rows in splits.items():
        coverage = len(np.unique(labels[rows], axis=0))
        print(f"  {SPLIT_NAMES[name]}  {len(rows):,} 条（{len(rows) / len(labels):.2%}），{coverage} 种组合")

    print("\n基本缺陷样本数及其在各集合中的占比")
    counts = {name: labels[rows].sum(axis=0) for name, rows in splits.items()}
    for column, defect in enumerate(DEFECT_NAMES):
        stats = [f"{SPLIT_NAMES[name]} {counts[name][column]:,.0f}（{counts[name][column] / len(rows):.2%}）"
                 for name, rows in splits.items()]
        print(f"  C{column + 2} {defect}  {'  '.join(stats)}")


def save_outputs(bundle, splits, tensor_path, split_path):
    tensor_path.parent.mkdir(parents=True, exist_ok=True)
    pending = []
    try:
        for path, save in ((tensor_path, lambda stream: torch.save(bundle, stream)),
                           (split_path, lambda stream: np.savez(stream, **splits))):
            with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
                pending.append((Path(stream.name), path))
                save(stream)
        for temporary, path in pending:
            temporary.replace(path)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_OUTPUT, help="清洗后的 .npz 数据文件")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT.parent, help="输出目录，默认为 data")
    parser.add_argument("--seed", type=int, default=10, help="切分用的随机种子，默认为 10")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed 必须为非负整数。")

    tensor_path = args.output_dir / "wafer_tensors.pt"
    split_path = args.output_dir / "splits.npz"
    try:
        if args.path.resolve() in (tensor_path.resolve(), split_path.resolve()):
            raise ValueError("输出路径与输入文件相同。")
        with open_npz(args.path) as archive:
            maps, labels = archive["arr_0"], archive["arr_1"]
            original_indices = archive["original_indices"]
        validate_dataset(maps, labels)
        if original_indices.shape != (len(maps),) or original_indices.dtype.kind not in "iu":
            raise ValueError("original_indices 应为长度与样本数相同的一维整数数组。")
        if (original_indices.min() < 0 or int(original_indices.max()) > np.iinfo(np.int64).max
                or np.unique(original_indices).size != len(maps)):
            raise ValueError("original_indices 必须是互不重复的非负 64 位整数索引。")
        validate_labels(labels, check_reference_order=False)
        contains_three, unexpected = find_pixel_anomalies(maps)
        if contains_three.any() or unexpected:
            raise ValueError("晶圆图仍含有超出 {0, 1, 2} 的像素，请先完成清洗。")

        splits = stratified_split(labels, args.seed)
        bundle = {
            "images": encode_images(maps),
            "labels": torch.from_numpy(labels.astype(np.float32)),
            "original_indices": torch.from_numpy(original_indices.astype(np.int64)),
            "splits": {name: torch.from_numpy(rows) for name, rows in splits.items()},
            "seed": args.seed,
        }
        save_outputs(bundle, splits, tensor_path, split_path)
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile, EOFError) as error:
        parser.exit(1, f"预处理失败。{error}\n")

    print(f"晶圆图 Tensor 形状 = {tuple(bundle['images'].shape)}，数据类型 = {bundle['images'].dtype}")
    print("通道顺序为空白位置、测试通过、测试失败。模型输入可按批次转为 float32。")
    print(f"标签 Tensor 形状 = {tuple(bundle['labels'].shape)}，数据类型 = {bundle['labels'].dtype}")
    print_distribution(labels, splits)
    print(f"\nTensor 文件 = {tensor_path.resolve()}")
    print(f"切分索引文件 = {split_path.resolve()}")


if __name__ == "__main__":
    main()
