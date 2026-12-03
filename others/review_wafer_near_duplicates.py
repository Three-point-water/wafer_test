"""打印近重复筛查结果，并为每对候选样本生成对照图。"""

import argparse
import json
from math import isclose
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

if __package__:
    from .audit_wafer_npz import SPLIT_NAMES, open_npz, validate_dataset
    from .clean_wafer_npz import DEFAULT_OUTPUT
    from .inspect_wafer_npz import DEFECT_NAMES
else:
    from audit_wafer_npz import SPLIT_NAMES, open_npz, validate_dataset
    from clean_wafer_npz import DEFAULT_OUTPUT
    from inspect_wafer_npz import DEFECT_NAMES


DEFAULT_REPORT = DEFAULT_OUTPUT.parent / "near_duplicates.json"
DEFAULT_FIGURES = DEFAULT_OUTPUT.parent / "near_duplicate_review"
PIXEL_COLORS = ("#F2F5F8", "#BDCAD7", "#25384B")
DIFFERENCE_COLORS = ("#C74323", "#0575B3", "#7949AD")
PIXEL_LABELS = ("空白", "测试通过", "测试失效")
DIFFERENCE_LABELS = ("通过→失效", "失效→通过", "有效区域变化")


def align_and_compare(maps, pair):
    i, j = pair["left_index"], pair["right_index"]
    dy, dx = pair["right_shift_y"], pair["right_shift_x"]
    if any(type(row) is not int or not 0 <= row < len(maps) for row in (i, j)):
        raise ValueError("报告含有超出范围的样本索引。")
    if any(type(shift) is not int or abs(shift) > 2 for shift in (dy, dx)):
        raise ValueError("报告中的水平或垂直平移量必须在 -2 到 2 像素之间。")
    if not np.isin(maps[[i, j]], (0, 1, 2)).all():
        raise ValueError(f"样本 {i} 或 {j} 含有未知像素值。")

    # 与筛查脚本使用相同的补零坐标系，保留平移后的边缘晶粒。
    left = np.pad(maps[i].astype(np.uint8), 2)
    right = np.zeros_like(left)
    right[2 + dy:54 + dy, 2 + dx:54 + dx] = maps[j]
    changed = left != right
    active_union = np.count_nonzero((left != 0) | (right != 0))
    failed_left, failed_right = left == 2, right == 2
    failed_union = np.count_nonzero(failed_left | failed_right)
    count = np.count_nonzero(changed)
    rate = count / max(active_union, 1)
    iou = np.count_nonzero(failed_left & failed_right) / failed_union if failed_union else 1.0
    if (count != pair["pixel_difference_count"]
            or not isclose(rate, pair["pixel_difference_rate"], abs_tol=1e-12)
            or not isclose(iou, pair["defect_iou"], abs_tol=1e-12)):
        raise ValueError(f"样本 {i} 与 {j} 的复算分数和报告不一致，请核对输入数据。")

    categories = (
        (left == 1) & (right == 2),
        (left == 2) & (right == 1),
        changed & ((left == 0) | (right == 0)),
    )
    return left, right, categories, rate, iou


def draw_review(path, title, subtitle, panel_labels, maps, categories, counts, assessment, fonts):
    heading, panel_font, body = fonts
    side, gap, margin = 336, 24, 36
    width = margin * 2 + side * 3 + gap * 2
    sheet = Image.new("RGB", (width, 635), "#FFFFFF")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 23), title, font=heading, fill="#14283A")
    draw.text((margin, 69), subtitle, font=body, fill="#40576C")
    draw.line((margin, 102, width - margin, 102), fill="#D6DFE8", width=1)

    colors = np.array([ImageColor.getrgb(color) for color in PIXEL_COLORS], dtype=np.uint8)
    muted = np.array([(248, 250, 252), (225, 233, 241), (199, 211, 224)], dtype=np.uint8)
    difference = muted[maps[0]]
    for mask, color in zip(categories, DIFFERENCE_COLORS):
        difference[mask] = ImageColor.getrgb(color)

    panels = (colors[maps[0]], colors[maps[1]], difference)
    for column, (rgb, (label, details)) in enumerate(zip(panels, panel_labels)):
        x = margin + column * (side + gap)
        draw.text((x, 117), label, font=panel_font, fill="#14283A")
        draw.text((x, 147), details, font=body, fill="#40576C")
        sheet.paste(Image.fromarray(rgb).resize((side, side), Image.Resampling.NEAREST), (x, 176))
        draw.rectangle((x - 1, 175, x + side, 512), outline="#D6DFE8")

    for y, palette, names in (
        (529, PIXEL_COLORS, PIXEL_LABELS),
        (563, DIFFERENCE_COLORS, tuple(f"{name} {count} 个" for name, count in zip(DIFFERENCE_LABELS, counts))),
    ):
        x = margin
        for color, name in zip(palette, names):
            draw.rectangle((x, y + 5, x + 14, y + 19), fill=color, outline="#BAC7D3")
            draw.text((x + 23, y), name, font=body, fill="#25384B")
            x += int(draw.textlength(name, font=body)) + 55

    draw.text((margin, 600), assessment, font=body, fill="#40576C")
    sheet.save(path)


def review(args):
    with args.report.open(encoding="utf-8") as stream:
        report = json.load(stream)
    dataset = args.dataset if args.dataset is not None else Path(report["dataset"])
    with open_npz(dataset) as archive:
        maps, labels = archive["arr_0"], archive["arr_1"]
        original_indices = archive["original_indices"]
    validate_dataset(maps, labels)
    if original_indices.shape != (len(maps),) or original_indices.dtype.kind not in "iu":
        raise ValueError("original_indices 须为与样本数一致的一维整数数组。")

    pairs = []
    for group in report["split_pairs"]:
        if group["candidate_count"] != len(group["candidates"]):
            raise ValueError("报告中的候选数量与明细不一致。")
        left_split, right_split = group["left"], group["right"]
        for pair in group["candidates"]:
            left, right, categories, rate, iou = align_and_compare(maps, pair)
            if rate > report["max_pixel_difference_rate"] or iou < report["min_defect_iou"]:
                raise ValueError("报告含有超出近重复筛查阈值的样本对。")
            for side in ("left", "right"):
                row = pair[f"{side}_index"]
                if (original_indices[row] != pair[f"{side}_original_index"]
                        or labels[row].tolist() != pair[f"{side}_label"]):
                    raise ValueError(f"样本 {row} 的原始索引或标签与筛查报告不一致。")
            pairs.append((left_split, right_split, pair, left, right, categories, rate, iou))

    print(f"近重复候选共 {len(pairs)} 对，索引从 0 开始。")
    if not pairs:
        return

    fonts = tuple(ImageFont.truetype(args.font, size) for size in (32, 22, 18))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for number, (left_split, right_split, pair, left, right, categories, rate, iou) in enumerate(pairs, start=1):
        i, j = pair["left_index"], pair["right_index"]
        raw_i, raw_j = int(original_indices[i]), int(original_indices[j])
        dy, dx = pair["right_shift_y"], pair["right_shift_x"]
        counts = tuple(np.count_nonzero(mask) for mask in categories)
        same_label = np.array_equal(labels[i], labels[j])
        label_i, label_j = (" + ".join(name for name, bit in zip(DEFECT_NAMES, labels[row]) if bit) or "正常"
                            for row in (i, j))
        codes_i, codes_j = ("/".join(f"C{column}" for column, bit in enumerate(labels[row], start=2) if bit) or "正常"
                            for row in (i, j))
        assessment = "对齐后像素完全相同" if sum(counts) == 0 else "符合轻微像素扰动特征"
        if not same_label:
            assessment += "，两图标签不同，需优先复核"
        title = f"候选 {number:02d}  {SPLIT_NAMES[left_split]} × {SPLIT_NAMES[right_split]}"
        subtitle = f"差异 {sum(counts)} 个晶粒（{rate:.2%}）   失效区域 IoU {iou:.2%}   右图平移（行 {dy:+d}，列 {dx:+d}）"
        panel_labels = (
            (f"A  参考图  ·  {codes_i}", f"原始索引 {raw_i}  ·  清洗后 {i}"),
            (f"B  对齐后  ·  {codes_j}", f"原始索引 {raw_j}  ·  清洗后 {j}"),
            ("差异图", "以 A → B 的方向标注变化"),
        )
        path = args.output_dir / f"pair_{number:02d}_{left_split}_{right_split}_{raw_i}_{raw_j}.png"
        draw_review(path, title, subtitle, panel_labels, (left, right), categories, counts,
                    assessment + "。同一实体晶圆需由来源记录确认。", fonts)
        print(f"\n{title}")
        print(f"  A 原始索引 {raw_i}，清洗后 {i}，{label_i}")
        print(f"  B 原始索引 {raw_j}，清洗后 {j}，{label_j}")
        print(f"  {subtitle}")
        print("  " + "，".join(f"{name} {count} 个" for name, count in zip(DIFFERENCE_LABELS, counts)))
        print(f"  复核结论为{assessment}。")
        print(f"  对照图 = {path.resolve()}")

    print("\n同一实体晶圆或 GAN 生成来源需通过来源记录确认。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="近重复筛查的 JSON 报告")
    parser.add_argument("--dataset", type=Path, help="清洗后的数据文件，默认使用报告中记录的路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURES, help="对照图输出目录")
    parser.add_argument("--font", default="msyh.ttc", help="绘图使用的中文字体文件，默认使用微软雅黑")
    args = parser.parse_args()
    try:
        review(args)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as error:
        parser.exit(1, f"复核失败。{error}\n")


if __name__ == "__main__":
    main()
