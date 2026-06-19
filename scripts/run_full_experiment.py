import argparse
import subprocess
import sys
from pathlib import Path


def run(command: list[str]) -> None:
    print("\n" + "=" * 88)
    print(" ".join(command))
    print("=" * 88)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full custom PatchCore experiment.")
    parser.add_argument("--data-root", default="data/MVTecAD")
    parser.add_argument("--output-dir", default="results/custom_patchcore")
    parser.add_argument("--categories", nargs="+", default=["bottle", "capsule", "hazelnut"])
    parser.add_argument("--sampling-ratios", nargs="+", type=float, default=[0.1])
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument("--neighbor-aggregation", choices=["min", "mean"], default="min")
    parser.add_argument("--image-score-pooling", choices=["max", "mean", "topk_mean"], default="topk_mean")
    parser.add_argument("--image-score-topk-ratio", type=float, default=0.01)
    parser.add_argument("--threshold-quantile", type=float, default=0.97)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    run(
        [
            sys.executable,
            "scripts/profile_mvtec.py",
            "--data-root",
            args.data_root,
            "--output",
            str(Path(args.output_dir) / "data_profile.csv"),
        ]
    )

    for ratio in args.sampling_ratios:
        ratio_tag = f"ratio_{str(ratio).replace('.', '_')}"
        output_dir = args.output_dir if len(args.sampling_ratios) == 1 else str(Path(args.output_dir) / ratio_tag)
        for category in args.categories:
            run(
                [
                    sys.executable,
                    "scripts/custom_patchcore.py",
                    "--phase",
                    "train_test",
                    "--data-root",
                    args.data_root,
                    "--category",
                    category,
                    "--output-dir",
                    output_dir,
                    "--sampling-ratio",
                    str(ratio),
                    "--num-neighbors",
                    str(args.num_neighbors),
                    "--neighbor-aggregation",
                    args.neighbor_aggregation,
                    "--image-score-pooling",
                    args.image_score_pooling,
                    "--image-score-topk-ratio",
                    str(args.image_score_topk_ratio),
                    "--threshold-quantile",
                    str(args.threshold_quantile),
                    "--image-size",
                    str(args.image_size),
                    "--batch-size",
                    str(args.batch_size),
                    "--num-workers",
                    str(args.num_workers),
                    "--device",
                    args.device,
                ]
            )

        run(
            [
                sys.executable,
                "scripts/summarize_results.py",
                "--results-root",
                output_dir,
                "--output-csv",
                str(Path(output_dir) / "summary_metrics.csv"),
                "--output-figure",
                str(Path(output_dir) / "summary_metrics.png"),
            ]
        )


if __name__ == "__main__":
    main()
