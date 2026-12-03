"""剔除含像素值 3 的样本，并对像素完全相同的晶圆图去重。"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

if __package__:
    from .audit_wafer_npz import DEFAULT_DATASET, REFERENCE_LABEL_SPANS, load_dataset, pixel_digest
else:
    from audit_wafer_npz import DEFAULT_DATASET, REFERENCE_LABEL_SPANS, load_dataset, pixel_digest


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data/Wafer_Map_Datasets_cleaned.npz"


def find_pixel_anomalies(maps):
    contains_three = np.zeros(len(maps), dtype=bool)
    unexpected = []
    for start in range(0, len(maps), 256):
        batch = maps[start:start + 256]
        is_three = batch == 3
        contains_three[start:start + len(batch)] = is_three.any(axis=(1, 2))
        invalid = (batch != 0) & (batch != 1) & (batch != 2) & ~is_three
        unexpected.extend((start + np.flatnonzero(invalid.any(axis=(1, 2)))).tolist())
    return contains_three, unexpected


def validate_labels(labels, check_reference_order):
    binary = np.isin(labels, (0, 1)).all(axis=1)
    if not binary.all():
        invalid = np.flatnonzero(~binary)
        raise ValueError(f"发现 {len(invalid):,} 条含非二值元素的标签，原始索引示例 {invalid[:5].tolist()}。")

    patterns = ["".join(str(int(bit)) for bit in row) for row in labels]
    allowed = {pattern for _, pattern in REFERENCE_LABEL_SPANS}
    unknown = [index for index, pattern in enumerate(patterns) if pattern not in allowed]
    if unknown:
        raise ValueError(f"发现 {len(unknown):,} 条文档未定义的标签组合，原始索引示例 {unknown[:5]}。")

    if check_reference_order:
        if len(labels) != REFERENCE_LABEL_SPANS[-1][0]:
            raise ValueError("原始数据的样本数应为 38,015。")
        start = 0
        for end, expected in REFERENCE_LABEL_SPANS:
            for index in range(start, end):
                if patterns[index] != expected:
                    raise ValueError(f"原始索引 {index} 的标签为 {patterns[index]}，文档预期为 {expected}。")
            start = end


def find_retained_indices(maps, labels, contains_three):
    first_index = {}
    retained = []
    for index, wafer in enumerate(maps):
        digest = pixel_digest(wafer)
        first = first_index.setdefault(digest, index)
        if first == index:
            if not contains_three[index]:
                retained.append(index)
        elif not np.array_equal(wafer, maps[first]):
            raise ValueError(f"原始索引 {first} 与 {index} 的像素摘要相同，但实际像素不同。")
        elif not np.array_equal(labels[index], labels[first]):
            raise ValueError(f"原始索引 {first} 与 {index} 的晶圆图完全相同，但标签冲突。")
    if not retained:
        raise ValueError("清洗后没有剩余样本。")
    return np.asarray(retained, dtype=np.int64)


def save_dataset(output, maps, labels, original_indices):
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(
                stream, arr_0=maps[original_indices], arr_1=labels[original_indices],
                original_indices=original_indices,
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_DATASET, help="原始 .npz 数据文件")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="清洗结果的 .npz 路径，默认保存在 data 目录")
    args = parser.parse_args()

    try:
        source = args.path.resolve()
        output = args.output.resolve()
        if source == output:
            raise ValueError("输入和输出必须是不同文件。")
        if output.suffix.lower() != ".npz":
            raise ValueError("输出文件的扩展名必须为 .npz。")

        maps, labels = load_dataset(source)
        contains_three, unexpected = find_pixel_anomalies(maps)
        if unexpected:
            raise ValueError(
                f"发现 {len(unexpected):,} 条样本含有超出 {{0, 1, 2, 3}} 的像素，"
                f"原始索引示例 {unexpected[:5]}。请确认如何处理这类像素。"
            )
        validate_labels(labels, check_reference_order=source == DEFAULT_DATASET.resolve())
        retained = find_retained_indices(maps, labels, contains_three)
        save_dataset(output, maps, labels, retained)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
        parser.exit(1, f"清洗失败。{error}\n")

    removed_three = int(contains_three.sum())
    removed_duplicates = len(maps) - removed_three - len(retained)
    print(f"原始样本数 = {len(maps):,}")
    print(f"剔除含像素值 3 的样本数 = {removed_three:,}")
    print(f"从剩余样本中移除的重复项数 = {removed_duplicates:,}")
    print(f"清洗后样本数 = {len(retained):,}")
    print(f"输出文件 = {output}")


if __name__ == "__main__":
    main()
