"""检查清洗后的 MixedWM38 数据结构、标签分布、异常和跨集泄漏。"""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

if __package__:
    from .audit_wafer_npz import (
        REFERENCE_LABEL_SPANS, audit_duplicates, audit_labels, audit_pixels,
        audit_splits, load_splits, open_npz, validate_dataset,
    )
    from .clean_wafer_npz import DEFAULT_OUTPUT
    from .inspect_wafer_npz import DEFECT_NAMES
else:
    from audit_wafer_npz import (
        REFERENCE_LABEL_SPANS, audit_duplicates, audit_labels, audit_pixels,
        audit_splits, load_splits, open_npz, validate_dataset,
    )
    from clean_wafer_npz import DEFAULT_OUTPUT
    from inspect_wafer_npz import DEFECT_NAMES


def audit_reference_labels(original_indices, patterns, limit):
    if original_indices is None:
        print("缺少 original_indices 字段，按原始索引核对标签需要该映射。")
        return

    span_ends, expected_patterns = zip(*REFERENCE_LABEL_SPANS)
    span_numbers = np.searchsorted(span_ends, original_indices, side="right")
    mismatches = []
    for row, (observed, span) in enumerate(zip(patterns, span_numbers)):
        expected = expected_patterns[span]
        if observed != expected:
            mismatches.append((row, int(original_indices[row]), observed, expected))
    print(f"与原始索引对应的文档标签不一致的样本数 = {len(mismatches):,}")
    print(f"  示例（清洗后索引，原始索引，实际标签，预期标签） = {mismatches[:limit]}")


def print_defect_counts(patterns):
    counts = Counter(pattern for pattern in patterns if pattern is not None)
    print(f"\n各缺陷样本数（统计基于 {sum(counts.values()):,} 条二值标签）")
    for column, name in enumerate(DEFECT_NAMES):
        positives = sum(count for pattern, count in counts.items() if pattern[column] == "1")
        print(f"  C{column + 2} {name}  {positives:,} 条")

    documented = {pattern for _, pattern in REFERENCE_LABEL_SPANS}
    columns = {pattern: tuple(i for i, bit in enumerate(pattern) if bit == "1")
               for pattern in documented.union(counts)}
    print(f"\n各缺陷组合样本数（实际出现 {len(counts):,} 种二值组合）")
    for pattern in sorted(columns, key=lambda pattern: (len(columns[pattern]), columns[pattern])):
        names = " + ".join(DEFECT_NAMES[i] for i in columns[pattern]) or "正常"
        marker = "（文档未定义）" if pattern not in documented else ""
        print(f"  {pattern}  {names}{marker}  {counts[pattern]:,} 条")


def inspect_cleaned_dataset(path, split_path, limit):
    with open_npz(path) as archive:
        fields = archive.files
        maps, labels = archive["arr_0"], archive["arr_1"]
        original_indices = archive["original_indices"] if "original_indices" in fields else None
    validate_dataset(maps, labels)

    print(f"数据文件 = {path.resolve()}")
    print(f"数据字段 = {fields}")
    print(f"样本总数 = {len(maps):,}，报告中的样本索引从 0 开始")
    print(f"arr_0（晶圆图） 形状 = {maps.shape}，数据类型 = {maps.dtype}")
    print(f"arr_1（缺陷标签） 形状 = {labels.shape}，数据类型 = {labels.dtype}")
    if original_indices is not None:
        print(f"original_indices（原始索引） 形状 = {original_indices.shape}，数据类型 = {original_indices.dtype}")
        if original_indices.shape != (len(maps),) or original_indices.dtype.kind not in "iu":
            raise ValueError("original_indices 应为长度与样本数相同的一维整数数组。")
        original_count = REFERENCE_LABEL_SPANS[-1][0]
        if original_indices.min() < 0 or original_indices.max() >= original_count:
            raise ValueError(f"original_indices 的取值须在 [0, {original_count}) 内。")
        if np.unique(original_indices).size != len(maps):
            raise ValueError("original_indices 含有重复索引。")

    splits = load_splits(split_path, len(maps)) if split_path is not None else None
    audit_pixels(maps, limit)
    patterns = audit_labels(labels, check_reference_order=False, limit=limit)
    audit_reference_labels(original_indices, patterns, limit)
    print_defect_counts(patterns)
    exact, transformed, keys = audit_duplicates(maps, patterns, limit)

    if splits is None:
        print("\n跨集检查需要实际切分索引，请使用 --split-indices 指定文件。")
    else:
        audit_splits("实际切分的跨集检查", splits, exact, transformed, keys, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_OUTPUT, help="清洗后的 .npz 数据文件")
    parser.add_argument("--split-indices", type=Path, metavar="NPZ",
                        help="切分索引文件，字段为 train 和 val 或 test，索引对应清洗后行号")
    parser.add_argument("--examples", type=int, default=5, help="每项检查显示的示例上限，默认为 5")
    args = parser.parse_args()
    if args.examples < 0:
        parser.error("--examples 必须为非负整数。")

    try:
        inspect_cleaned_dataset(args.path, args.split_indices, args.examples)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
        parser.exit(1, f"检查失败。{error}\n")


if __name__ == "__main__":
    main()
