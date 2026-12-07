"""在固定切分上训练三个种子的三通道独热 WaferDeformableCNN。"""

from train_wafer_deformable_cnn_multi_seed import DATA_DIR, main as run_multi_seed


def main():
    run_multi_seed(
        input_channels=3,
        description=__doc__,
        default_output_dir=DATA_DIR / "wafer_deformable_cnn_multi_seed_one_hot",
    )


if __name__ == "__main__":
    main()
