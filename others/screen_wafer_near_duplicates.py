"""按像素差异和失效区域重合度筛查跨数据集的近重复晶圆图。"""

import argparse
from itertools import combinations, product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np

if __package__:
    from .audit_wafer_npz import SPLIT_NAMES, load_splits, open_npz, validate_dataset
    from .clean_wafer_npz import DEFAULT_OUTPUT, find_pixel_anomalies, validate_labels
else:
    from audit_wafer_npz import SPLIT_NAMES, load_splits, open_npz, validate_dataset
    from clean_wafer_npz import DEFAULT_OUTPUT, find_pixel_anomalies, validate_labels


class Features(NamedTuple):
    active: np.ndarray
    failed: np.ndarray
    active_count: np.ndarray
    failed_count: np.ndarray
    quadrants: np.ndarray
    tiles: np.ndarray


def extract_features(maps, dy=0, dx=0):
    # 补零留出平移空间，边缘晶粒不会因平移而被裁掉。
    canvas = np.zeros((len(maps), 56, 56), dtype=np.uint8)
    canvas[:, 2 + dy:54 + dy, 2 + dx:54 + dx] = maps
    active = canvas != 0
    failed = canvas == 2
    tiles = failed.reshape(-1, 4, 14, 4, 14).sum(axis=(2, 4), dtype=np.int16)
    quadrants = tiles.reshape(-1, 2, 2, 2, 2).sum(axis=(2, 4), dtype=np.int16)
    return Features(
        np.packbits(active.reshape(-1, 56 * 56), axis=1).view(np.uint64),
        np.packbits(failed.reshape(-1, 56 * 56), axis=1).view(np.uint64),
        active.sum(axis=(1, 2), dtype=np.int32),
        tiles.sum(axis=(1, 2), dtype=np.int32),
        quadrants.reshape(-1, 4),
        tiles.reshape(-1, 16),
    )


def bit_count(bits):
    return np.bitwise_count(bits).sum(axis=1, dtype=np.int32)


def match_query(reference, query, row, max_difference, min_iou):
    # 有效区域并集最多比查询图的有效区域多 D 个像素，D 为像素差异数。
    # 若 D / 并集 <= 阈值，则 D <= 阈值 * 查询有效面积 / (1 - 阈值)。
    radius = int(max_difference * int(query.active_count[row]) / (1 - max_difference) + 1e-9)
    failed_count = int(query.failed_count[row])
    start, stop = np.searchsorted(reference.failed_count,
                                  [failed_count - radius, failed_count + radius + 1])
    if start == stop:
        return ()

    # 分块失效像素数的绝对差之和是实际像素差异的下界。
    coarse = np.abs(reference.quadrants[start:stop] - query.quadrants[row]).sum(axis=1)
    candidates = start + np.flatnonzero(coarse <= radius)
    detailed = np.abs(reference.tiles[candidates] - query.tiles[row]).sum(axis=1)
    candidates = candidates[detailed <= radius]
    if not len(candidates):
        return ()

    failed = reference.failed[candidates]
    failed_intersection = bit_count(failed & query.failed[row])
    failed_union = reference.failed_count[candidates] + failed_count - failed_intersection
    iou = failed_intersection / np.maximum(failed_union, 1)
    iou[failed_union == 0] = 1
    keep = iou >= min_iou
    candidates, failed, iou = candidates[keep], failed[keep], iou[keep]
    if not len(candidates):
        return ()

    active = reference.active[candidates]
    differences = bit_count((active ^ query.active[row]) | (failed ^ query.failed[row]))
    area = bit_count(active | query.active[row])
    rates = differences / np.maximum(area, 1)
    keep = rates <= max_difference
    return zip(candidates[keep].tolist(), differences[keep].tolist(),
               rates[keep].tolist(), iou[keep].tolist())


def scan_pair(maps, reference_rows, query_rows, max_difference, min_iou, max_shift):
    features = [extract_features(maps[reference_rows[start:start + 256]])
                for start in range(0, len(reference_rows), 256)]
    reference = Features(*(np.concatenate(field) for field in zip(*features)))
    order = np.argsort(reference.failed_count, kind="stable")
    reference = Features(*(field[order] for field in reference))
    reference_rows = reference_rows[order]

    offsets = sorted(product(range(-max_shift, max_shift + 1), repeat=2),
                     key=lambda offset: abs(offset[0]) + abs(offset[1]))
    matches = {}
    for start in range(0, len(query_rows), 128):
        rows = query_rows[start:start + 128]
        wafers = maps[rows]
        for dy, dx in offsets:
            query = extract_features(wafers, dy, dx)
            for row, query_index in enumerate(rows):
                for target, count, rate, iou in match_query(reference, query, row, max_difference, min_iou):
                    pair = (int(reference_rows[target]), int(query_index))
                    score = (rate, -iou, abs(dy) + abs(dx))
                    if pair not in matches or score < matches[pair][0]:
                        matches[pair] = (score, count, dy, dx)
    return matches


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def screen(args):
    if args.output.resolve() in (args.path.resolve(), args.split_indices.resolve()):
        raise ValueError("报告路径与输入文件相同。")
    with open_npz(args.path) as archive:
        maps, labels = archive["arr_0"], archive["arr_1"]
        original_indices = archive["original_indices"]
    validate_dataset(maps, labels)
    validate_labels(labels, check_reference_order=False)
    if (original_indices.shape != (len(maps),) or original_indices.dtype.kind not in "iu"
            or original_indices.min() < 0 or np.unique(original_indices).size != len(maps)):
        raise ValueError("original_indices 须为与样本数一致且互不重复的非负整数数组。")
    contains_three, unexpected = find_pixel_anomalies(maps)
    if contains_three.any() or unexpected:
        raise ValueError("晶圆图仍含有超出 {0, 1, 2} 的像素，请先完成清洗。")
    maps = maps.astype(np.uint8, copy=False)

    splits = load_splits(args.split_indices, len(maps))
    all_rows = np.concatenate(list(splits.values()))
    if np.unique(all_rows).size != all_rows.size:
        raise ValueError("切分含有重复或跨集共享索引，请先修正索引。")

    report = {
        "dataset": str(args.path.resolve()),
        "split_indices": str(args.split_indices.resolve()),
        "gan_provenance": "来源未知，报告为全体样本的近重复候选",
        "max_pixel_difference_rate": args.max_difference,
        "min_defect_iou": args.min_defect_iou,
        "max_shift_pixels": args.max_shift,
        "split_pairs": [],
    }
    for (left, left_rows), (right, right_rows) in combinations(splits.items(), 2):
        total = len(left_rows) * len(right_rows)
        print(f"检查{SPLIT_NAMES[left]}与{SPLIT_NAMES[right]}的 {total:,} 对跨集样本", flush=True)
        matches = scan_pair(maps, left_rows, right_rows, args.max_difference, args.min_defect_iou, args.max_shift)
        candidates = []
        for (i, j), (score, count, dy, dx) in sorted(matches.items(), key=lambda item: (item[1][0], item[0])):
            candidates.append({
                "left_index": i, "right_index": j,
                "left_original_index": int(original_indices[i]), "right_original_index": int(original_indices[j]),
                "left_label": labels[i].tolist(), "right_label": labels[j].tolist(),
                "pixel_difference_count": count, "pixel_difference_rate": score[0],
                "defect_iou": -score[1], "right_shift_y": dy, "right_shift_x": dx,
            })
        report["split_pairs"].append({"left": left, "right": right, "compared_pairs": total,
                                      "candidate_count": len(candidates), "candidates": candidates})
        print(f"  近重复候选 {len(candidates):,} 对", flush=True)
    save_report(args.output, report)
    print(f"报告文件 = {args.output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_OUTPUT, help="清洗后的数据文件")
    parser.add_argument("--split-indices", type=Path, default=DEFAULT_OUTPUT.parent / "splits.npz",
                        help="包含 train、val 或 test 的切分索引文件")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT.parent / "near_duplicates.json",
                        help="JSON 报告输出路径")
    parser.add_argument("--max-difference", type=float, default=0.02, help="最大有效晶粒像素差异率，默认为 0.02")
    parser.add_argument("--min-defect-iou", type=float, default=0.85, help="最小失效区域交并比，默认为 0.85")
    parser.add_argument("--max-shift", type=int, choices=(0, 1, 2), default=1, help="各方向允许的最大平移像素数")
    args = parser.parse_args()
    if not 0 <= args.max_difference < 1 or not 0 <= args.min_defect_iou <= 1:
        parser.error("差异率阈值须在 [0, 1) 内，交并比阈值须在 [0, 1] 内。")
    if not hasattr(np, "bitwise_count"):
        parser.error("此脚本需要 NumPy 2.0 或更高版本。")
    try:
        screen(args)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
        parser.exit(1, f"筛查失败。{error}\n")


if __name__ == "__main__":
    main()
