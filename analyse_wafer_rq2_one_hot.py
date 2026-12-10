"""复用三个三通道独热模型的最佳权重，在固定测试集上分析缺陷共存。"""

from analyse_wafer_rq2 import DATA_DIR, main as run_rq2


def main():
    run_rq2(
        training_dir=DATA_DIR / "wafer_deformable_cnn_multi_seed_one_hot",
        expected_channels=3,
        description=__doc__,
    )


if __name__ == "__main__":
    main()
