"""检查 MixedWM38 的异常像素、标签错误、重复晶圆图和跨集泄漏。"""

import argparse
from collections import Counter, defaultdict
from hashlib import blake2b
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "reference/archive/Wafer_Map_Datasets.npz"
SPLIT_NAMES = {"train": "训练集", "val": "验证集", "test": "测试集"}
# Description.pdf, ordered by the documented zero-based index. Ends are exclusive.
REFERENCE_LABEL_SPANS = (
    (2000, "10100010"),
    (3000, "10100000"),
    (4000, "10010010"),
    (5000, "10010000"),
    (6000, "10101010"),
    (7000, "10101000"),
    (8000, "10011010"),
    (9000, "10011000"),
    (10000, "10001010"),
    (11000, "10001000"),
    (12000, "10000010"),
    (13000, "10000000"),
    (14000, "01100010"),
    (15000, "01100000"),
    (16000, "01010010"),
    (17000, "01010000"),
    (18000, "01101010"),
    (19000, "01101000"),
    (20000, "01011010"),
    (21000, "01011000"),
    (22000, "01001010"),
    (23000, "01001000"),
    (24000, "01000010"),
    (25000, "01000000"),
    (26000, "00100000"),
    (27000, "00010000"),
    (28000, "00101010"),
    (29000, "00101000"),
    (30000, "00011010"),
    (31000, "00011000"),
    (32000, "00001010"),
    (33000, "00001000"),
    (33866, "00000001"),
    (34866, "00000000"),
    (35015, "00000100"),
    (36015, "00100010"),
    (37015, "00010010"),
    (38015, "00000010"),
)


def open_npz(path):
    archive = np.load(path, allow_pickle=False)
    if isinstance(archive, np.ndarray):
        raise ValueError(f"请提供 .npz 文件，当前路径为 {path}。")
    return archive


def load_dataset(path):
    with open_npz(path) as archive:
        maps, labels = archive["arr_0"], archive["arr_1"]
    validate_dataset(maps, labels)
    return maps, labels


def validate_dataset(maps, labels):
    if maps.ndim != 3 or maps.shape[1:] != (52, 52) or len(maps) < 2:
        raise ValueError("arr_0 的形状应为 (N, 52, 52)，且至少包含两条样本。")
    if labels.shape != (len(maps), 8):
        raise ValueError("arr_1 的形状应为 (N, 8)，且样本数应与 arr_0 一致。")
    if maps.dtype.kind not in "buif" or labels.dtype.kind not in "buif":
        raise ValueError("数组元素必须为实数或布尔值。")


def audit_pixels(maps, limit):
    bad_values = Counter()
    affected = []
    for start in range(0, len(maps), 256):
        block = maps[start:start + 256]
        invalid = (block != 0) & (block != 1) & (block != 2)
        affected.extend((np.flatnonzero(invalid.any(axis=(1, 2))) + start).tolist())
        values, counts = np.unique(block[invalid], return_counts=True)
        bad_values.update({str(value): int(count) for value, count in zip(values, counts)})
    print(f"\n超出 {{0, 1, 2}} 的像素有 {sum(bad_values.values()):,} 个，涉及 {len(affected):,} 条样本")
    print(f"  最常见的异常像素值（值，次数） = {bad_values.most_common(limit)}")
    print(f"  样本索引示例 = {affected[:limit]}")


def audit_labels(labels, check_reference_order, limit):
    binary = np.isin(labels, (0, 1)).all(axis=1)
    patterns = ["".join(str(int(bit)) for bit in row) if valid else None
                for row, valid in zip(labels, binary)]
    allowed = {pattern for _, pattern in REFERENCE_LABEL_SPANS}
    invalid = np.flatnonzero(~binary).tolist()
    unknown = [index for index, pattern in enumerate(patterns)
               if pattern is not None and pattern not in allowed]
    print(f"\n含有非二值元素的标签数 = {len(invalid):,}")
    print(f"  示例（索引，标签） = {[(i, labels[i].tolist()) for i in invalid[:limit]]}")
    print(f"超出文档所列 38 种组合的二值标签数 = {len(unknown):,}")
    print(f"  示例（索引，标签） = {[(i, patterns[i]) for i in unknown[:limit]]}")

    if check_reference_order:
        mismatches = []
        start = 0
        for end, expected in REFERENCE_LABEL_SPANS:
            mismatches.extend((i, patterns[i], expected) for i in range(start, end)
                              if patterns[i] != expected)
            start = end
        print(f"与文档中同一索引的标签不一致的样本数 = {len(mismatches):,}")
        print(f"  示例（索引，实际标签，预期标签） = {mismatches[:limit]}")
    return patterns


def pixel_digest(wafer):
    return blake2b(wafer.tobytes(), digest_size=16).digest()


def group_duplicates(maps):
    exact = defaultdict(list)
    transformed = defaultdict(list)
    exact_keys = []
    for index, wafer in enumerate(maps):
        original = pixel_digest(wafer)
        exact_keys.append(original)
        exact[original].append(index)

        # All eight orientations share the same minimum digest.
        orientations = [original, pixel_digest(np.fliplr(wafer))]
        for turns in (1, 2, 3):
            rotated = np.rot90(wafer, turns)
            orientations.extend((pixel_digest(rotated), pixel_digest(np.fliplr(rotated))))
        transformed[min(orientations)].append(index)

    exact_groups = [group for group in exact.values() if len(group) > 1]
    transformed_groups = [group for group in transformed.values()
                          if len({exact_keys[i] for i in group}) > 1]
    return exact_groups, transformed_groups, exact_keys


def audit_duplicates(maps, patterns, limit):
    exact, transformed, keys = group_duplicates(maps)
    conflicts = [group for group in exact
                 if len({patterns[i] for i in group if patterns[i] is not None}) > 1]
    print(f"\n完全相同的晶圆图有 {len(exact):,} 组，涉及 {sum(map(len, exact)):,} 条样本")
    print(f"  重复组索引示例 = {[group[:limit] for group in exact[:limit]]}")
    print(f"完全相同但二值标签冲突的组数 = {len(conflicts):,}")
    for group in conflicts[:limit]:
        print(f"  示例（索引，标签） = {[(i, patterns[i]) for i in group[:limit]]}")
    print(f"原图不同、旋转或镜像后相同的晶圆图组数 = {len(transformed):,}")
    return exact, transformed, keys


def load_splits(path, sample_count):
    with open_npz(path) as archive:
        if "train" not in archive.files or not {"val", "test"}.intersection(archive.files):
            raise ValueError("切分文件必须包含 train，以及 val 和 test 中至少一个字段。")
        splits = {}
        for name in ("train", "val", "test"):
            if name not in archive.files:
                continue
            indices = archive[name]
            if indices.ndim != 1 or indices.dtype.kind not in "iu" or not indices.size:
                raise ValueError(f"{SPLIT_NAMES[name]}（{name}）必须为非空的一维整数索引数组。")
            if indices.min() < 0 or indices.max() >= sample_count:
                raise ValueError(f"{SPLIT_NAMES[name]}（{name}）含有超出 [0, {sample_count}) 的索引。")
            splits[name] = indices
    return splits


def audit_splits(title, splits, exact_groups, transformed_groups, exact_keys, limit):
    print(f"\n{title}")
    members = {name: set(indices.tolist()) for name, indices in splits.items()}
    for name, indices in splits.items():
        repeated = len(indices) - len(members[name])
        print(f"  {SPLIT_NAMES[name]}共 {len(indices):,} 条索引，其中 {repeated:,} 条为重复项")
    # Exact matches need distinct indices. Transformed matches need distinct original pixels.
    checks = (
        ("完全相同的晶圆图", exact_groups, range(len(exact_keys))),
        ("旋转或镜像后相同的晶圆图", transformed_groups, exact_keys),
    )
    for (left_name, left), (right_name, right) in combinations(members.items(), 2):
        overlap = sorted(left & right)
        print(f"  {SPLIT_NAMES[left_name]}与{SPLIT_NAMES[right_name]}共享 {len(overlap):,} 条索引，示例 {overlap[:limit]}")
        for description, groups, identities in checks:
            matches = []
            for group in groups:
                left_members = {identities[i]: i for i in group if i in left}
                right_members = {identities[i]: i for i in group if i in right}
                pair = next(((i, j) for left_id, i in left_members.items()
                             for right_id, j in right_members.items() if left_id != right_id), None)
                if pair is not None:
                    matches.append(pair)
            print(f"    {description}有 {len(matches):,} 组跨集，索引对示例 {matches[:limit]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_DATASET, help=".npz 数据文件的路径")
    parser.add_argument("--split-indices", type=Path, metavar="NPZ",
                        help="切分索引文件，须包含从 0 开始的 train 索引及 val 或 test 索引")
    parser.add_argument("--check-reference-order", action="store_true",
                        help="对原始数据的副本按文档索引核对标签")
    parser.add_argument("--examples", type=int, default=5, help="每项检查显示的示例上限，默认为 5")
    args = parser.parse_args()
    if args.examples < 0:
        parser.error("--examples 必须为非负整数。")

    try:
        maps, labels = load_dataset(args.path)
        check_order = args.check_reference_order or args.path.resolve() == DEFAULT_DATASET.resolve()
        if check_order and len(maps) != REFERENCE_LABEL_SPANS[-1][0]:
            raise ValueError("按文档索引核对标签要求数据集恰好包含 38,015 条样本。")
        splits = load_splits(args.split_indices, len(maps)) if args.split_indices else None
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
        parser.exit(1, f"审计失败。{error}\n")

    print(f"审计 {len(maps):,} 条样本，索引从 0 开始")
    print(f"数据文件 = {args.path.resolve()}")
    audit_pixels(maps, args.examples)
    patterns = audit_labels(labels, check_order, args.examples)
    exact, transformed, keys = audit_duplicates(maps, patterns, args.examples)

    if splits is not None:
        audit_splits("自定义切分", splits, exact, transformed, keys, args.examples)
    else:
        # Reproduce the reference script's shuffled, unstratified train_test_split.
        order = np.random.RandomState(10).permutation(len(maps))
        test_count = (len(maps) + 4) // 5
        test, train = order[:test_count], order[test_count:]
        audit_splits("参考代码的完整切分（测试集占 20%，随机种子为 10）", {"train": train, "test": test},
                     exact, transformed, keys, args.examples)
        audit_splits("参考模型实际使用的训练与验证子集", {"train": train[:1000], "val": test[:1000]},
                     exact, transformed, keys, args.examples)


if __name__ == "__main__":
    main()
