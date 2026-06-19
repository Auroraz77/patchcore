import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


METRIC_NAMES = ["image_AUROC", "image_F1Score", "pixel_AUROC", "pixel_F1Score"]


def load_rows(results_root: Path) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    for category_dir in sorted(item for item in results_root.iterdir() if item.is_dir()):
        metrics_path = category_dir / "custom_patchcore_metrics.json"
        config_path = category_dir / "custom_patchcore_config.json"
        checkpoint_path = category_dir / "custom_patchcore_memory_bank.pt"
        if not metrics_path.exists():
            continue

        with metrics_path.open("r", encoding="utf-8") as file:
            metrics = json.load(file)
        config = {}
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as file:
                config = json.load(file)

        row: dict[str, str | float] = {
            "category": category_dir.name,
            "sampling_ratio": config.get("sampling_ratio", ""),
            "num_neighbors": config.get("num_neighbors", ""),
            "neighbor_aggregation": config.get("neighbor_aggregation", ""),
            "image_score_pooling": config.get("image_score_pooling", ""),
            "image_score_topk_ratio": config.get("image_score_topk_ratio", ""),
            "threshold_quantile": config.get("threshold_quantile", ""),
            "memory_bank_file": str(checkpoint_path),
        }
        for metric_name in METRIC_NAMES:
            row[metric_name] = float(metrics.get(metric_name, 0.0))
        rows.append(row)
    return rows


def save_csv(rows: list[dict[str, str | float]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "category",
        "sampling_ratio",
        "num_neighbors",
        "neighbor_aggregation",
        "image_score_pooling",
        "image_score_topk_ratio",
        "threshold_quantile",
        *METRIC_NAMES,
        "memory_bank_file",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary CSV to {output_csv}")


def save_figure(rows: list[dict[str, str | float]], output_figure: Path) -> None:
    if not rows:
        print("No rows found. Skip figure.")
        return

    categories = [str(row["category"]) for row in rows]
    x_positions = range(len(categories))
    width = 0.18
    colors = ["#2563eb", "#16a34a", "#f97316", "#9333ea"]

    fig, axis = plt.subplots(figsize=(10, 5))
    for index, metric_name in enumerate(METRIC_NAMES):
        values = [float(row[metric_name]) for row in rows]
        offsets = [position + (index - 1.5) * width for position in x_positions]
        axis.bar(offsets, values, width=width, label=metric_name, color=colors[index])

    axis.set_title("Custom PatchCore Metrics on MVTec AD")
    axis.set_xlabel("Category")
    axis.set_ylabel("Score")
    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(categories)
    axis.set_ylim(0, 1.05)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=2)
    fig.tight_layout()
    output_figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_figure, dpi=180)
    plt.close(fig)
    print(f"Saved summary figure to {output_figure}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize custom PatchCore metrics.")
    parser.add_argument("--results-root", default="results/custom_patchcore")
    parser.add_argument("--output-csv", default="results/custom_patchcore/summary_metrics.csv")
    parser.add_argument("--output-figure", default="results/custom_patchcore/summary_metrics.png")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    rows = load_rows(results_root)
    save_csv(rows, Path(args.output_csv))
    save_figure(rows, Path(args.output_figure))

    for row in rows:
        print(
            f"{row['category']}: "
            f"image_AUROC={float(row['image_AUROC']):.4f}, "
            f"pixel_AUROC={float(row['pixel_AUROC']):.4f}, "
            f"pixel_F1={float(row['pixel_F1Score']):.4f}"
        )


if __name__ == "__main__":
    main()
