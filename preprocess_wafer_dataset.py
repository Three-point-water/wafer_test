"""一键检查、审计和清洗 MixedWM38，再生成 Tensor 与分层切分索引。"""

import argparse
from collections import Counter, defaultdict
from hashlib import blake2b
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "reference/archive/Wafer_Map_Datasets.npz"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data"
CLEANED_NAME = "Wafer_Map_Datasets_cleaned.npz"
TENSOR_NAME = "wafer_tensors.pt"
SPLIT_NAME = "splits.npz"
DIE_CODES = {0: "空白位置", 1: "测试通过", 2: "测试失败"}
DEFECT_NAMES = (
    "中心缺陷", "环形缺陷", "边缘局部缺陷", "边缘环形缺陷",
    "局部缺陷", "近全片缺陷", "划痕", "随机缺陷",
)
SPLIT_NAMES = {"train": "训练集", "val": "验证集", "test": "测试集"}

# Description.pdf 中的原始标签区间。起始索引由上一段的结束索引给出，结束索引不包含在内。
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
        fields = archive.files
        maps, labels = archive["arr_0"], archive["arr_1"]
    if maps.ndim != 3 or maps.shape[1:] != (52, 52) or len(maps) < 3:
        raise ValueError("arr_0 的形状应为 (N, 52, 52)，且至少包含三条样本。")
    if labels.shape != (len(maps), len(DEFECT_NAMES)):
        raise ValueError("arr_1 的形状应为 (N, 8)，且样本数应与 arr_0 一致。")
    if maps.dtype.kind not in "buif" or labels.dtype.kind not in "buif":
        raise ValueError("数组元素必须为实数或布尔值。")
    return fields, maps, labels


def scan_pixels(maps):
    counts = Counter()
    affected = []
    unexpected = []
    contains_three = np.zeros(len(maps), dtype=bool)
    for start in range(0, len(maps), 256):
        block = maps[start:start + 256]
        values, frequencies = np.unique(block, return_counts=True)
        for value, frequency in zip(values.tolist(), frequencies.tolist()):
            counts["NaN" if np.isnan(value) else value] += frequency

        has_three = block == 3
        invalid = (block != 0) & (block != 1) & (block != 2)
        contains_three[start:start + len(block)] = has_three.any(axis=(1, 2))
        affected.extend((start + np.flatnonzero(invalid.any(axis=(1, 2)))).tolist())
        unexpected.extend((start + np.flatnonzero((invalid & ~has_three).any(axis=(1, 2)))).tolist())
    return counts, affected, unexpected, contains_three


def print_inspection(path, fields, maps, labels, counts, binary, index):
    print("[1/4] 检查原始数据")
    print(f"数据文件 = {path}")
    print(f"数据字段 = {fields}")
    print(f"arr_0（晶圆图） 形状 = {maps.shape}，数据类型 = {maps.dtype}")
    print(f"arr_1（缺陷标签） 形状 = {labels.shape}，数据类型 = {labels.dtype}")
    print(f"样本总数 = {len(maps):,}")
    print("像素值及出现次数")
    for value in sorted(counts, key=lambda value: (value == "NaN", float(value))):
        print(f"  {value}（{DIE_CODES.get(value, '文档未定义')}） {counts[value]:,} 个")

    valid_labels = labels[binary]
    print(f"\n各缺陷样本数（统计基于 {len(valid_labels):,} 条二值标签）")
    for column, (name, count) in enumerate(zip(DEFECT_NAMES, valid_labels.sum(axis=0)), start=2):
        print(f"  C{column} {name}  {int(count):,} 条")
    print(f"不同标签组合数 = {len(np.unique(valid_labels, axis=0))}")
    defect_counts, sample_counts = np.unique(valid_labels.sum(axis=1), return_counts=True)
    print("按每条样本的缺陷类型数统计")
    for defects, count in zip(defect_counts, sample_counts):
        print(f"  {int(defects)} 种缺陷  {count:,} 条样本")

    active = [name for name, flag in zip(DEFECT_NAMES, labels[index]) if flag == 1]
    label_name = "、".join(active) or "正常"
    print(f"\n样本索引 {index}（从 0 开始）")
    print(f"  标签 = {labels[index].tolist()}（{label_name if binary[index] else '含非二值元素'}）")
    print("  中心 8 × 8 像素")
    print(maps[index, 22:30, 22:30])


def audit_labels(labels, patterns, check_order, limit):
    allowed = {pattern for _, pattern in REFERENCE_LABEL_SPANS}
    invalid = [i for i, pattern in enumerate(patterns) if pattern is None]
    unknown = [i for i, pattern in enumerate(patterns) if pattern is not None and pattern not in allowed]
    print(f"\n含有非二值元素的标签数 = {len(invalid):,}")
    print(f"  示例（索引，标签） = {[(i, labels[i].tolist()) for i in invalid[:limit]]}")
    print(f"超出文档所列 38 种组合的二值标签数 = {len(unknown):,}")
    print(f"  示例（索引，标签） = {[(i, patterns[i]) for i in unknown[:limit]]}")

    mismatches = []
    if check_order:
        start = 0
        for end, expected in REFERENCE_LABEL_SPANS:
            mismatches.extend((i, patterns[i], expected) for i in range(start, end) if patterns[i] != expected)
            start = end
        print(f"与文档中同一索引的标签不一致的样本数 = {len(mismatches):,}")
        print(f"  示例（索引，实际标签，预期标签） = {mismatches[:limit]}")
    return bool(invalid or unknown or mismatches)


def pixel_digest(wafer):
    return blake2b(wafer.tobytes(), digest_size=16).digest()


def group_duplicates(maps):
    exact = defaultdict(list)
    transformed = defaultdict(list)
    keys = []
    for index, wafer in enumerate(maps):
        key = pixel_digest(wafer)
        keys.append(key)
        exact[key].append(index)
        orientations = [key, pixel_digest(np.fliplr(wafer))]
        for turns in (1, 2, 3):
            rotated = np.rot90(wafer, turns)
            orientations.extend((pixel_digest(rotated), pixel_digest(np.fliplr(rotated))))
        transformed[min(orientations)].append(index)
    exact_groups = [group for group in exact.values() if len(group) > 1]
    transformed_groups = [group for group in transformed.values() if len({keys[i] for i in group}) > 1]
    return exact_groups, transformed_groups, keys


def load_splits(path, sample_count):
    with open_npz(path) as archive:
        if "train" not in archive.files or not {"val", "test"}.intersection(archive.files):
            raise ValueError("切分文件必须包含 train，以及 val 和 test 中至少一个字段。")
        splits = {name: archive[name] for name in SPLIT_NAMES if name in archive.files}
    for name, indices in splits.items():
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not indices.size:
            raise ValueError(f"{SPLIT_NAMES[name]}（{name}）必须为非空的一维整数索引数组。")
        if indices.min() < 0 or indices.max() >= sample_count:
            raise ValueError(f"{SPLIT_NAMES[name]}（{name}）含有超出 [0, {sample_count}) 的索引。")
    return splits


def audit_splits(title, splits, exact_groups, transformed_groups, keys, limit):
    print(f"\n{title}")
    members = {name: set(indices.tolist()) for name, indices in splits.items()}
    for name, indices in splits.items():
        repeated = len(indices) - len(members[name])
        print(f"  {SPLIT_NAMES[name]}共 {len(indices):,} 条索引，其中 {repeated:,} 条为重复项")

    checks = (
        ("完全相同的晶圆图", exact_groups, range(len(keys))),
        ("旋转或镜像后相同的晶圆图", transformed_groups, keys),
    )
    for (left_name, left), (right_name, right) in combinations(members.items(), 2):
        overlap = sorted(left & right)
        print(f"  {SPLIT_NAMES[left_name]}与{SPLIT_NAMES[right_name]}共享 {len(overlap):,} 条索引，示例 {overlap[:limit]}")
        for description, groups, identities in checks:
            matches = []
            for group in groups:
                left_rows = {identities[i]: i for i in group if i in left}
                right_rows = {identities[i]: i for i in group if i in right}
                pair = next(((i, j) for left_id, i in left_rows.items()
                             for right_id, j in right_rows.items() if left_id != right_id), None)
                if pair is not None:
                    matches.append(pair)
            print(f"    {description}有 {len(matches):,} 组跨集，索引对示例 {matches[:limit]}")


def audit_duplicates(maps, patterns, split_path, limit):
    exact, transformed, keys = group_duplicates(maps)
    conflicts = [group for group in exact if len({patterns[i] for i in group if patterns[i] is not None}) > 1]
    print(f"\n完全相同的晶圆图有 {len(exact):,} 组，涉及 {sum(map(len, exact)):,} 条样本")
    print(f"  重复组索引示例 = {[group[:limit] for group in exact[:limit]]}")
    print(f"完全相同但二值标签冲突的组数 = {len(conflicts):,}")
    for group in conflicts[:limit]:
        print(f"  示例（索引，标签） = {[(i, patterns[i]) for i in group[:limit]]}")
    print(f"原图不同、旋转或镜像后相同的晶圆图组数 = {len(transformed):,}")

    if split_path is not None:
        splits = load_splits(split_path, len(maps))
        audit_splits("原始数据的自定义切分", splits, exact, transformed, keys, limit)
    else:
        order = np.random.RandomState(10).permutation(len(maps))
        test_count = (len(maps) + 4) // 5
        test, train = order[:test_count], order[test_count:]
        audit_splits("原始参考切分（测试集占 20%，随机种子为 10）", {"train": train, "test": test},
                     exact, transformed, keys, limit)
        audit_splits("原始参考模型实际使用的子集", {"train": train[:1000], "val": test[:1000]},
                     exact, transformed, keys, limit)
    return exact, conflicts


def clean_dataset(maps, labels, contains_three, exact_groups):
    removed = contains_three.copy()
    for first, *duplicates in exact_groups:
        for index in duplicates:
            if not np.array_equal(maps[first], maps[index]):
                raise ValueError(f"原始索引 {first} 与 {index} 的像素摘要相同，但实际像素不同。")
        removed[duplicates] = True

    retained = np.flatnonzero(~removed).astype(np.int64)
    if len(retained) < 3:
        raise ValueError("清洗后不足三条样本，无法划分训练、验证和测试集。")
    removed_three = int(contains_three.sum())
    removed_duplicates = len(maps) - removed_three - len(retained)
    print(f"剔除含像素值 3 的样本数 = {removed_three:,}")
    print(f"从剩余样本中移除的重复项数 = {removed_duplicates:,}")
    print(f"清洗后样本数 = {len(retained):,}")
    return maps[retained], labels[retained], retained


def allocate_quota(counts, size):
    """按最大余数法分配固定总量。"""
    quota, remainders = np.divmod(counts * size, counts.sum())
    remaining = size - quota.sum()
    order = np.argsort(-remainders, kind="stable")
    quota[order[:remaining]] += 1
    return quota


def stratified_split(labels, seed):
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
    images = np.empty((len(maps), len(DIE_CODES), *maps.shape[1:]), dtype=np.uint8)
    for channel in DIE_CODES:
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


def save_outputs(output_dir, maps, labels, original_indices, bundle, splits):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".wafer_preprocess_") as directory:
        staging = Path(directory)
        np.savez_compressed(staging / CLEANED_NAME, arr_0=maps, arr_1=labels, original_indices=original_indices)
        torch.save(bundle, staging / TENSOR_NAME)
        np.savez(staging / SPLIT_NAME, **splits)
        for name in (CLEANED_NAME, TENSOR_NAME, SPLIT_NAME):
            (staging / name).replace(output_dir / name)


def preprocess(args):
    source = args.path.resolve()
    output_dir = args.output_dir.resolve()
    input_paths = {source}
    if args.split_indices is not None:
        input_paths.add(args.split_indices.resolve())
    for name in (CLEANED_NAME, TENSOR_NAME, SPLIT_NAME):
        target = output_dir / name
        if target.resolve() in input_paths:
            raise ValueError(f"输出路径与输入文件相同。{target}")
        if target.is_dir():
            raise ValueError(f"输出路径已是目录。{target}")

    fields, maps, labels = load_dataset(source)
    if not 0 <= args.index < len(maps):
        raise ValueError(f"样本索引 {args.index} 超出范围，数据集共有 {len(maps):,} 条样本。")
    check_order = args.check_reference_order or source == DEFAULT_DATASET.resolve()
    if check_order and len(maps) != REFERENCE_LABEL_SPANS[-1][0]:
        raise ValueError("按文档索引核对标签要求数据集恰好包含 38,015 条样本。")

    pixel_counts, affected, unexpected, contains_three = scan_pixels(maps)
    binary = np.isin(labels, (0, 1)).all(axis=1)
    patterns = ["".join(str(int(bit)) for bit in row) if valid else None for row, valid in zip(labels, binary)]
    print_inspection(source, fields, maps, labels, pixel_counts, binary, args.index)

    print("\n[2/4] 审计原始数据")
    invalid_pixels = Counter({value: count for value, count in pixel_counts.items() if value not in DIE_CODES})
    print(f"超出 {{0, 1, 2}} 的像素有 {sum(invalid_pixels.values()):,} 个，涉及 {len(affected):,} 条样本")
    print(f"  最常见的异常像素值（值，次数） = {invalid_pixels.most_common(args.examples)}")
    print(f"  样本索引示例 = {affected[:args.examples]}")
    bad_labels = audit_labels(labels, patterns, check_order, args.examples)
    exact, conflicts = audit_duplicates(maps, patterns, args.split_indices, args.examples)

    print("\n[3/4] 清洗数据")
    if unexpected:
        raise ValueError(f"发现 {len(unexpected):,} 条样本含有超出 {{0, 1, 2, 3}} 的像素，"
                         f"原始索引示例 {unexpected[:5]}。")
    if bad_labels or conflicts:
        raise ValueError("原始审计发现无效标签或重复图标签冲突，请核对审计结果中的索引。")
    maps, labels, original_indices = clean_dataset(maps, labels, contains_three, exact)

    print("\n[4/4] 编码并生成 8∶1∶1 分层切分")
    splits = stratified_split(labels, args.seed)
    bundle = {
        "images": encode_images(maps),
        "labels": torch.from_numpy(labels.astype(np.float32)),
        "original_indices": torch.from_numpy(original_indices),
        "splits": {name: torch.from_numpy(rows) for name, rows in splits.items()},
        "seed": args.seed,
    }
    save_outputs(output_dir, maps, labels, original_indices, bundle, splits)

    print(f"晶圆图 Tensor 形状 = {tuple(bundle['images'].shape)}，数据类型 = {bundle['images'].dtype}")
    print("通道顺序为空白位置、测试通过、测试失败。")
    print(f"标签 Tensor 形状 = {tuple(bundle['labels'].shape)}，数据类型 = {bundle['labels'].dtype}")
    print_distribution(labels, splits)
    print(f"\n清洗数据 = {output_dir / CLEANED_NAME}")
    print(f"Tensor 文件 = {output_dir / TENSOR_NAME}")
    print(f"切分索引文件 = {output_dir / SPLIT_NAME}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_DATASET, help="原始 .npz 数据文件")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="输出目录，默认为 data")
    parser.add_argument("--seed", type=int, default=10, help="分层切分随机种子，默认 %(default)s")
    parser.add_argument("--index", type=int, default=0, help="要预览的原始样本索引，默认 %(default)s")
    parser.add_argument("--examples", type=int, default=5, help="每项审计显示的示例上限，默认 %(default)s")
    parser.add_argument("--check-reference-order", action="store_true", help="对原始数据的副本按文档索引核对标签")
    parser.add_argument("--split-indices", type=Path, metavar="NPZ", help="供原始审计使用的切分文件，索引为原始行号")
    args = parser.parse_args()
    if args.seed < 0 or args.examples < 0:
        parser.error("--seed 和 --examples 必须为非负整数。")
    try:
        preprocess(args)
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile, EOFError) as error:
        parser.exit(1, f"预处理失败。{error}\n")


if __name__ == "__main__":
    main()
