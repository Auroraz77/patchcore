import argparse
import csv
from pathlib import Path


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def count_images(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS)


def collect_rows(data_root: Path) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for category_dir in sorted(item for item in data_root.iterdir() if item.is_dir()):
        category = category_dir.name
        for split in ("train", "test", "ground_truth"):
            split_dir = category_dir / split
            if not split_dir.exists():
                continue
            for defect_dir in sorted(item for item in split_dir.iterdir() if item.is_dir()):
                rows.append(
                    {
                        "category": category,
                        "split": split,
                        "defect_type": defect_dir.name,
                        "image_count": count_images(defect_dir),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile MVTec AD sample distribution.")
    parser.add_argument("--data-root", default="data/MVTecAD", help="MVTec AD root directory.")
    parser.add_argument("--output", default="results/data_profile.csv", help="Output CSV path.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    rows = collect_rows(data_root)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["category", "split", "defect_type", "image_count"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved data profile to {output}")
    for row in rows:
        print(f"{row['category']},{row['split']},{row['defect_type']},{row['image_count']}")


if __name__ == "__main__":
    main()
