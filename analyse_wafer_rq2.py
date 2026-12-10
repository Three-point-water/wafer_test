"""复用三种子训练的最佳权重，在固定测试集上分析缺陷共存。"""

import argparse
import json
import os
import re
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from train_wafer_deformable_cnn_multi_seed import DATA_DIR, DEFECT_NAMES, WaferDeformableCNN, load_subsets


TRAIN_RUNS = DATA_DIR / "wafer_deformable_cnn_multi_seed"
ANALYSE_DIR = Path(__file__).resolve().parent / "analyse"
ENCODING_DIRS = {1: "single_channel", 3: "three_channel_one_hot"}
FIGURE_FILES = {"recall_trends": "rq2_recall_trends.png", "recall_heatmap": "rq2_recall_heatmap.png"}


def locate_run(run_dir, *, training_dir=TRAIN_RUNS):
    if run_dir is None:
        summaries = list(training_dir.glob("run_*/summary.json"))
        if not summaries:
            raise FileNotFoundError(f"在 {training_dir} 中未找到完成的三种子运行。请通过 --run-dir 指定检查点目录。")
        latest = max(summaries, key=lambda path: path.stat().st_mtime_ns)
        run_dir = latest.parent
    if not run_dir.is_dir():
        raise FileNotFoundError(f"检查点目录不存在。{run_dir}")
    return run_dir.resolve()


def load_checkpoints(run_dir):
    files = []
    for path in run_dir.glob("seed_*.pt"):
        match = re.fullmatch(r"seed_([0-9]+)\.pt", path.name)
        if match and path.is_file():
            files.append((int(match[1]), path))
    if len(files) != 3 or len({seed for seed, _ in files}) != 3:
        raise ValueError(f"{run_dir} 应包含三个不同种子的 seed_<种子>.pt。")

    checkpoints = []
    for seed, path in sorted(files):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if config["seed"] != seed:
            raise ValueError(f"{path.name} 的文件名与检查点中的种子不一致。")
        if config["probability_threshold"] != 0.5:
            raise ValueError(f"{path.name} 的评估阈值与 RQ2 的 0.5 不一致。")
        channels = checkpoint["model_state_dict"]["blocks.0.conv.weight"].shape[1]
        if config.get("input_channels", channels) != channels:
            raise ValueError(f"{path.name} 的输入通道配置与权重形状不一致。")
        checkpoints.append((seed, path, channels, checkpoint))

    if len({(checkpoint["config"]["tensors"], channels) for _, _, channels, checkpoint in checkpoints}) != 1:
        raise ValueError("三个检查点须使用同一份训练 Tensor 和相同的输入通道数。")
    return checkpoints


@torch.inference_mode()
def count_by_defect_number(model, loader, device):
    model.eval()
    types = len(DEFECT_NAMES)
    group_sizes = torch.zeros(types + 1, dtype=torch.int64, device=device)
    support = torch.zeros((types + 1, types), dtype=torch.int64, device=device)
    true_positives = torch.zeros_like(support)
    normal_false_alarms = torch.zeros((), dtype=torch.int64, device=device)
    group_numbers = torch.arange(types + 1, device=device)

    for images, labels in loader:
        images = images.to(device, dtype=torch.float32, non_blocking=True)
        actual = labels.to(device, non_blocking=True) == 1
        predicted = model(images) >= 0  # sigmoid(logit) >= 0.5
        groups = actual.sum(dim=1)[:, None] == group_numbers
        positives = groups[:, :, None] & actual[:, None, :]
        group_sizes += groups.sum(dim=0)
        support += positives.sum(dim=0)
        true_positives += (positives & predicted[:, None, :]).sum(dim=0)
        normal_false_alarms += (groups[:, 0] & predicted.any(dim=1)).sum()

    return {
        "group_sizes": group_sizes.tolist(),
        "support": support.tolist(),
        "true_positives": true_positives.tolist(),
        "normal_false_alarms": normal_false_alarms.item(),
    }


def summarize_rates(support, seeds, numerators):
    rates = [count / support for count in numerators] if support else [None] * len(seeds)
    return {
        "support": support,
        "by_seed": [
            {"seed": seed, "count": count, "rate": rate}
            for seed, count, rate in zip(seeds, numerators, rates)
        ],
        "mean": fmean(rates) if support else None,
        "sample_std": stdev(rates) if support else None,
    }


def summarize_groups(seeds, predictions):
    group_sizes = predictions[0]["group_sizes"]
    support = predictions[0]["support"]
    groups = []
    for number, size in enumerate(group_sizes[1:], start=1):
        if not size:
            continue
        defects = []
        for index, name in enumerate(DEFECT_NAMES):
            hits = [result["true_positives"][number][index] for result in predictions]
            defects.append({
                "defect": f"C{index + 2}",
                "name": name,
                **summarize_rates(support[number][index], seeds, hits),
            })
        groups.append({"true_defect_count": number, "test_samples": size, "defects": defects})
    false_alarms = [result["normal_false_alarms"] for result in predictions]
    return groups, summarize_rates(group_sizes[0], seeds, false_alarms)


def format_rate(value):
    return "N/A" if value is None else f"{value:.2%}"


def format_std(value):
    return "N/A" if value is None else f"{100 * value:.2f}"


def markdown_table(header, rows):
    separator = ["---"] * len(header)
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (header, separator, *rows))


def recall_tables(groups):
    if not groups:
        return ["测试集中没有带缺陷的晶圆。"]

    counts = [group["true_defect_count"] for group in groups]
    classes = list(zip(*(group["defects"] for group in groups), strict=True))
    header = ["缺陷", *(f"K = {count}" for count in counts)]
    rows = []
    for defects in classes:
        label = f"{defects[0]['defect']} {defects[0]['name']}"
        cells = [
            f"{format_rate(item['mean'])} ± {format_std(item['sample_std'])} pp (n={item['support']:,})"
            if item["support"] else "N/A (n=0)"
            for item in defects
        ]
        rows.append([label, *cells])
    sections = [
        "K 是一张晶圆上真实存在的缺陷类型数。每格显示三种子召回率均值、"
        "样本标准差（pp，百分点）和正例数 n。",
        markdown_table(header, rows),
    ]
    if counts[0] == 1 and len(counts) > 1:
        changes = []
        for defects, row in zip(classes, rows, strict=True):
            baseline = defects[0]["mean"]
            deltas = [
                f"{100 * (item['mean'] - baseline):+.2f}" if item["mean"] is not None and baseline is not None else "N/A"
                for item in defects[1:]
            ]
            changes.append([row[0], *deltas])
        sections.extend((
            "### 相对单缺陷组的召回率变化",
            "同一缺陷在各混合组的均值减去单缺陷组的均值，单位为百分点。"
            "各组的缺陷组合和样本分布可能不同，表中差值描述这份测试集上的变化。",
            markdown_table([header[0], *header[2:]], changes),
        ))
    return sections


def save_figures(summary, directory):
    groups = summary["groups"]
    if not groups:
        return {}
    try:
        from matplotlib import colormaps
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        import numpy as np
    except ImportError:
        print("Matplotlib 绘图组件不可用，本次保存表格报告和 JSON。", flush=True)
        return {}

    counts = [group["true_defect_count"] for group in groups]
    classes = list(zip(*(group["defects"] for group in groups), strict=True))
    means = np.array([[100 * item["mean"] if item["mean"] is not None else np.nan for item in row]
                      for row in classes])
    deviations = np.array([[100 * item["sample_std"] if item["sample_std"] is not None else np.nan for item in row]
                           for row in classes])
    encoding = "Single-channel" if summary["input_channels"] == 1 else "Three-channel one-hot"

    # 各类别共用百分比轴。有缺组时留空，避免在缺失组上连线。
    curve = Figure(figsize=(12, 6), constrained_layout=True)
    FigureCanvasAgg(curve)
    curve.suptitle(f"{encoding} — Recall by number of defect types", fontsize=16)
    curve.supxlabel("True defect types per wafer (K)")
    curve.supylabel("Recall (%)")
    axis_counts = range(counts[0], counts[-1] + 1)
    lower = min(0, np.nanmin(means - deviations)) - 4
    upper = max(100, np.nanmax(means + deviations)) + 4
    axes = curve.subplots(2, 4, sharex=True, sharey=True)
    for axis, defects, values, spreads in zip(axes.flat, classes, means, deviations, strict=True):
        axis.set_title(defects[0]["defect"], loc="left", fontweight="bold")
        axis.set_xticks(axis_counts)
        axis.set_xlim(counts[0] - 0.3, counts[-1] + 0.3)
        axis.set_yticks((0, 25, 50, 75, 100))
        axis.set_ylim(lower, upper)
        axis.grid(axis="y", color="#d7e1ea", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        if np.isfinite(values).any():
            value_at = dict(zip(counts, values, strict=True))
            spread_at = dict(zip(counts, spreads, strict=True))
            axis.errorbar(
                axis_counts, [value_at.get(count, np.nan) for count in axis_counts],
                yerr=[spread_at.get(count, np.nan) for count in axis_counts],
                color="#17658c", marker="o", capsize=3, linewidth=1.6,
            )
        else:
            axis.text(0.5, 0.5, "No positives", transform=axis.transAxes, ha="center", color="#53657a")

    heatmap = Figure(figsize=(max(6.6, 2.6 + 1.12 * len(counts)), 6), constrained_layout=True)
    FigureCanvasAgg(heatmap)
    heatmap.suptitle(f"{encoding} — Mean recall and support", fontsize=16)
    axis = heatmap.subplots()
    colors = colormaps["viridis"].copy()
    colors.set_bad("#e9edf2")
    grid = axis.imshow(np.ma.masked_invalid(means), cmap=colors, vmin=0, vmax=100,
                       aspect="auto", interpolation="nearest")
    axis.set_xticks(range(len(counts)), labels=[f"K = {count}" for count in counts])
    axis.set_yticks(range(len(classes)), labels=[defects[0]["defect"] for defects in classes])
    axis.set_xlabel("True defect types per wafer")
    axis.set_ylabel("Defect category")
    for row, defects in enumerate(classes):
        for column, item in enumerate(defects):
            support = item["support"]
            value = means[row, column]
            label = f"{value:.1f}%\nn={support:,}" if support else "N/A\nn=0"
            text_color = "#172836" if not support or value >= 60 else "white"
            axis.text(column, row, label, ha="center", va="center", color=text_color, fontsize=9)
    heatmap.colorbar(grid, ax=axis, label="Mean recall (%)")

    curve.savefig(directory / FIGURE_FILES["recall_trends"], dpi=180)
    heatmap.savefig(directory / FIGURE_FILES["recall_heatmap"], dpi=180)
    return FIGURE_FILES


def make_report(summary):
    headers = ["真实缺陷数", "组内晶圆数", "缺陷", "正例数"]
    headers += [f"种子 {seed}" for seed in summary["seeds"]]
    headers += ["召回率均值", "样本标准差（百分点）"]
    rows = []
    for group in summary["groups"]:
        for defect in group["defects"]:
            rates = [format_rate(item["rate"]) for item in defect["by_seed"]]
            rows.append([
                group["true_defect_count"], group["test_samples"],
                f"{defect['defect']} {defect['name']}", defect["support"], *rates,
                format_rate(defect["mean"]), format_std(defect["sample_std"]),
            ])
    normal = summary["normal_false_alarms"]
    false_alarm_rows = [
        [result["seed"], normal["support"], result["count"], format_rate(result["rate"])]
        for result in normal["by_seed"]
    ]
    average = format_rate(normal["mean"])
    deviation = format_std(normal["sample_std"])
    figures = summary.get("figures", {})
    plots = []
    if figures:
        plots = [
            "### 召回率趋势与热力图",
            "折线图的误差线表示三组种子的样本标准差。热力图标注召回率均值及正例数。",
            f"![逐类召回率趋势]({figures['recall_trends']})",
            f"![逐类召回率热力图]({figures['recall_heatmap']})",
        ]
    return "\n\n".join((
        "# RQ2 缺陷共存分析",
        f"- 检查点目录 `{summary['run_dir']}`\n"
        f"- 测试集来源 `{summary['tensors']}`\n"
        f"- 测试晶圆数 **{summary['test_samples']:,}**，输入通道数 **{summary['input_channels']}**，"
        f"预测概率阈值 **{summary['probability_threshold']:g}**。",
        "## 按真实缺陷数分组的逐类召回率",
        *recall_tables(summary["groups"]),
        *plots,
        "### 逐种子明细",
        markdown_table(headers, rows),
        "## 正常晶圆误报",
        "真实标签全为零的晶圆中，预测出至少一种缺陷的晶圆计为误报。",
        markdown_table(["种子", "正常晶圆数", "误报晶圆数", "误报率"], false_alarm_rows),
        f"误报率均值 **{average}**，样本标准差（百分点） **{deviation}**。",
    )) + "\n"


def save_results(summary):
    encoding = ENCODING_DIRS[summary["input_channels"]]
    output_root = ANALYSE_DIR / encoding
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root, prefix=".rq2_") as directory:
        pending = Path(directory)
        summary = {**summary, "figures": save_figures(summary, pending)}
        (pending / "rq2_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        (pending / "rq2_report.md").write_text(make_report(summary), encoding="utf-8")

        # 生成完全部产物后再更新固定目录，并避免并行运行交错写入。
        with (ANALYSE_DIR / f".rq2_{encoding}.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX)

            filenames = (*FIGURE_FILES.values(), "rq2_report.md", "rq2_summary.json")
            for name in filenames:
                if (output_root / name).is_dir():
                    raise IsADirectoryError(f"结果文件路径已是目录。{output_root / name}")
            for name in filenames:
                staged = pending / name
                destination = output_root / name
                if staged.is_file():
                    staged.replace(destination)
                else:
                    destination.unlink(missing_ok=True)
    return output_root


def analyse(args, *, training_dir=TRAIN_RUNS, expected_channels=None):
    run_dir = locate_run(args.run_dir, training_dir=training_dir)
    checkpoints = load_checkpoints(run_dir)
    input_channels = checkpoints[0][2]
    if expected_channels is not None and input_channels != expected_channels:
        raise ValueError(f"此入口需要 {expected_channels} 通道的模型检查点。当前检查点使用 {input_channels} 通道。")
    config = checkpoints[0][3]["config"]
    tensors = (args.tensors or Path(config["tensors"])).resolve()
    if not tensors.is_file():
        raise FileNotFoundError(f"Tensor 文件不存在。{tensors}。请用 --tensors 指定训练时使用的同一份文件。")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 环境无法使用 CUDA。")
    device = torch.device(device)
    subset = load_subsets(tensors)["test"]
    test_support = subset.dataset.tensors[1][subset.indices].sum(dim=0).tolist()
    for _, path, _, checkpoint in checkpoints:
        if checkpoint["test"]["support"] != test_support:
            raise ValueError(f"{path.name} 记录的测试集正例数与当前 Tensor 不一致。")

    batch_size = args.batch_size or config["batch_size"]
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, pin_memory=device.type == "cuda")
    predictions, runs = [], []
    for seed, path, _, checkpoint in checkpoints:
        print(f"在测试集上评估种子 {seed} 的最佳检查点 {path.name}", flush=True)
        model = WaferDeformableCNN(input_channels=input_channels).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        predictions.append(count_by_defect_number(model, loader, device))
        runs.append({"seed": seed, "checkpoint": path.name, "best_epoch": checkpoint["best_epoch"]})
        del model

    seeds = [run["seed"] for run in runs]
    groups, normal = summarize_groups(seeds, predictions)
    summary = {
        "run_dir": str(run_dir),
        "tensors": str(tensors),
        "split": "test",
        "test_samples": len(subset),
        "input_channels": input_channels,
        "probability_threshold": 0.5,
        "seeds": seeds,
        "runs": runs,
        "groups": groups,
        "normal_false_alarms": normal,
    }
    output = save_results(summary)
    print(f"RQ2 分析结果 = {output}")


def main(*, training_dir=TRAIN_RUNS, expected_channels=None, description=__doc__):
    parser = argparse.ArgumentParser(description=description, epilog="已安装 Matplotlib 时同时生成 PNG 折线图和热力图。")
    parser.add_argument("--run-dir", type=Path,
                        help=f"含三份检查点的训练运行目录。默认使用 {training_dir} 中最近完成的运行")
    parser.add_argument("--tensors", type=Path, help="训练时使用的 Tensor 文件。默认读取检查点记录的路径")
    parser.add_argument("--batch-size", type=int, help="推理批大小。默认使用训练批大小")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="评估设备。默认优先使用 CUDA")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size 必须为正整数。")
    try:
        analyse(args, training_dir=training_dir, expected_channels=expected_channels)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"分析失败。{error}\n")


if __name__ == "__main__":
    main()
