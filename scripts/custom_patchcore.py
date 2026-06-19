import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import precision_recall_curve, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass
class PatchCoreConfig:
    data_root: str
    category: str
    output_dir: str
    backbone: str = "wide_resnet50_2.racm_in1k"
    out_indices: tuple[int, int] = (2, 3)
    image_size: int = 256
    batch_size: int = 16
    num_workers: int = 4
    sampling_ratio: float = 0.1
    num_neighbors: int = 9
    neighbor_aggregation: str = "min"
    image_score_pooling: str = "topk_mean"
    image_score_topk_ratio: float = 0.01
    threshold_quantile: float = 0.98
    device: str = "cuda"
    seed: int = 42


class MVTecDataset(Dataset):
    def __init__(self, root: Path, category: str, split: str, image_size: int) -> None:
        self.root = root
        self.category = category
        self.split = split
        self.category_dir = root / category
        self.image_size = image_size
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.samples = self._collect_samples()

    def _collect_samples(self) -> list[dict[str, object]]:
        samples: list[dict[str, object]] = []
        if self.split == "train":
            image_dirs = [self.category_dir / "train" / "good"]
        else:
            image_dirs = sorted(path for path in (self.category_dir / "test").iterdir() if path.is_dir())

        for image_dir in image_dirs:
            defect_type = image_dir.name
            for image_path in sorted(image_dir.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                label = 0 if defect_type == "good" else 1
                mask_path = None
                if self.split != "train" and label == 1:
                    mask_path = self.category_dir / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"
                samples.append(
                    {
                        "image_path": image_path,
                        "mask_path": mask_path,
                        "defect_type": defect_type,
                        "label": label,
                    }
                )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        image_path = Path(sample["image_path"])
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image)

        if sample["mask_path"] is None:
            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        else:
            mask_image = Image.open(Path(sample["mask_path"])).convert("L")
            mask_image = mask_image.resize((self.image_size, self.image_size), Image.NEAREST)
            mask = (np.asarray(mask_image) > 0).astype(np.uint8)

        return {
            "image": image_tensor,
            "mask": torch.from_numpy(mask),
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "image_path": str(image_path),
            "defect_type": str(sample["defect_type"]),
        }


class FeatureExtractor(nn.Module):
    def __init__(self, backbone: str, out_indices: tuple[int, int]) -> None:
        super().__init__()
        self.model = timm.create_model(backbone, pretrained=True, features_only=True, out_indices=out_indices)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.model(images)
        target_size = features[0].shape[-2:]
        resized = []
        for feature in features:
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            resized.append(feature)
        embedding = torch.cat(resized, dim=1)
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding


class ProgressBar:
    def __init__(self, total: int, description: str) -> None:
        self.total = max(total, 1)
        self.description = description
        self.start_time = time.time()
        self.current = 0

    def update(self, step: int = 1) -> None:
        self.current += step
        percent = min(self.current / self.total, 1.0)
        filled = int(30 * percent)
        bar = "#" * filled + "-" * (30 - filled)
        elapsed = time.time() - self.start_time
        speed = self.current / elapsed if elapsed > 0 else 0.0
        message = (
            f"\r{self.description} [{bar}] "
            f"{self.current}/{self.total} {percent * 100:5.1f}% "
            f"{speed:.2f} batch/s"
        )
        sys.stdout.write(message)
        sys.stdout.flush()

    def close(self) -> None:
        sys.stdout.write("\n")
        sys.stdout.flush()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_memory_bank(model: FeatureExtractor, loader: DataLoader, device: torch.device) -> torch.Tensor:
    patches = []
    progress = ProgressBar(len(loader), "Extracting train features")
    for batch in loader:
        images = batch["image"].to(device)
        embedding = model(images)
        embedding = embedding.permute(0, 2, 3, 1).reshape(-1, embedding.shape[1])
        patches.append(embedding.cpu())
        progress.update()
    progress.close()
    return torch.cat(patches, dim=0)


def sample_memory_bank(memory_bank: torch.Tensor, ratio: float, seed: int) -> torch.Tensor:
    if not 0 < ratio <= 1:
        raise ValueError("--sampling-ratio must be in the interval (0, 1].")
    sample_size = max(1, int(len(memory_bank) * ratio))
    print(f"Sampling memory bank: keeping {sample_size} / {len(memory_bank)} patches ({ratio:.2%})")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(memory_bank), generator=generator)[:sample_size]
    return memory_bank[indices].contiguous()


def nearest_neighbor_scores(
    patches: torch.Tensor,
    memory_bank: torch.Tensor,
    num_neighbors: int,
    aggregation: str,
    chunk_size: int = 4096,
) -> torch.Tensor:
    scores = []
    memory_bank = memory_bank.to(patches.device)
    for start in range(0, len(patches), chunk_size):
        chunk = patches[start : start + chunk_size]
        distances = torch.cdist(chunk, memory_bank)
        nearest = distances.topk(k=min(num_neighbors, distances.shape[1]), dim=1, largest=False).values
        if aggregation == "min":
            scores.append(nearest[:, 0])
        elif aggregation == "mean":
            scores.append(nearest.mean(dim=1))
        else:
            raise ValueError("--neighbor-aggregation must be 'min' or 'mean'.")
    return torch.cat(scores, dim=0)


def image_level_score(score_map: torch.Tensor, pooling: str, topk_ratio: float) -> float:
    flat_scores = score_map.reshape(-1)
    if pooling == "max":
        return float(flat_scores.max().item())
    if pooling == "mean":
        return float(flat_scores.mean().item())
    if pooling == "topk_mean":
        k = max(1, int(len(flat_scores) * topk_ratio))
        return float(flat_scores.topk(k=k, largest=True).values.mean().item())
    raise ValueError("--image-score-pooling must be one of: max, mean, topk_mean.")


def train(config: PatchCoreConfig) -> Path:
    set_seed(config.seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    data_root = Path(config.data_root)
    output_dir = Path(config.output_dir) / config.category
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = MVTecDataset(data_root, config.category, "train", config.image_size)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    model = FeatureExtractor(config.backbone, config.out_indices).to(device)
    print(f"Training PatchCore memory bank for category: {config.category}")
    print(f"Backbone: {config.backbone}, image_size: {config.image_size}, batch_size: {config.batch_size}")
    memory_bank = build_memory_bank(model, loader, device)
    sampled_bank = sample_memory_bank(memory_bank, config.sampling_ratio, config.seed)

    checkpoint_path = output_dir / "custom_patchcore_memory_bank.pt"
    torch.save(
        {
            "memory_bank": sampled_bank,
            "config": asdict(config),
            "num_train_images": len(dataset),
            "num_memory_patches_before_sampling": len(memory_bank),
            "num_memory_patches_after_sampling": len(sampled_bank),
        },
        checkpoint_path,
    )

    with (output_dir / "custom_patchcore_config.json").open("w", encoding="utf-8") as file:
        json.dump(asdict(config), file, indent=2)

    print(f"Saved memory bank to {checkpoint_path}")
    print(f"Train images: {len(dataset)}")
    print(f"Memory patches: {len(memory_bank)} -> {len(sampled_bank)}")
    return checkpoint_path


def load_checkpoint(checkpoint_path: Path) -> tuple[torch.Tensor, PatchCoreConfig]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config_dict = checkpoint["config"]
    config_dict["out_indices"] = tuple(config_dict["out_indices"])
    return checkpoint["memory_bank"], PatchCoreConfig(**config_dict)


def normalize_map(score_map: np.ndarray) -> np.ndarray:
    minimum = float(score_map.min())
    maximum = float(score_map.max())
    if maximum - minimum < 1e-8:
        return np.zeros_like(score_map)
    return (score_map - minimum) / (maximum - minimum)


def best_f1_score(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-8)
    return float(np.nanmax(f1))


def save_visualization(
    image_path: str,
    gt_mask: np.ndarray,
    anomaly_map: np.ndarray,
    pred_mask: np.ndarray,
    output_path: Path,
) -> None:
    image = Image.open(image_path).convert("RGB").resize((anomaly_map.shape[1], anomaly_map.shape[0]))
    image_np = np.asarray(image)

    heatmap = cv2.applyColorMap((anomaly_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * image_np + 0.45 * heatmap).astype(np.uint8)

    pred_overlay = image_np.copy()
    contours, _ = cv2.findContours((pred_mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(pred_overlay, contours, contourIdx=-1, color=(255, 0, 0), thickness=2)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3), facecolor="#2b2b2b")
    panels = [
        ("Image", image_np, None),
        ("Gt Mask", gt_mask * 255, "gray"),
        ("Image + Anomaly Map", overlay, None),
        ("Image + Pred Mask", pred_overlay, None),
    ]
    for axis, (title, panel, cmap) in zip(axes, panels):
        axis.imshow(panel, cmap=cmap)
        axis.text(
            0.02,
            0.94,
            title,
            transform=axis.transAxes,
            color="white",
            fontsize=13,
            va="top",
            ha="left",
            bbox={"facecolor": "#777777", "edgecolor": "none", "pad": 2.5},
        )
        axis.axis("off")
        axis.set_facecolor("#000000")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005, wspace=0.0)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def evaluate(checkpoint_path: Path) -> dict[str, float]:
    memory_bank, config = load_checkpoint(checkpoint_path)
    set_seed(config.seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    data_root = Path(config.data_root)
    output_dir = Path(config.output_dir) / config.category
    vis_dir = output_dir / "custom_predictions"
    metrics_path = output_dir / "custom_patchcore_metrics.json"
    prediction_csv_path = output_dir / "custom_patchcore_predictions.csv"

    dataset = MVTecDataset(data_root, config.category, "test", config.image_size)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=config.num_workers)
    model = FeatureExtractor(config.backbone, config.out_indices).to(device)
    memory_bank = memory_bank.to(device)

    image_labels = []
    image_scores = []
    pixel_labels = []
    pixel_scores = []
    predictions = []

    with torch.inference_mode():
        progress = ProgressBar(len(loader), f"Testing {config.category}")
        for batch in loader:
            image = batch["image"].to(device)
            embedding = model(image)
            _, _, height, width = embedding.shape
            patches = embedding.permute(0, 2, 3, 1).reshape(-1, embedding.shape[1])
            patch_scores = nearest_neighbor_scores(
                patches,
                memory_bank,
                config.num_neighbors,
                config.neighbor_aggregation,
            )
            score_map = patch_scores.reshape(height, width)[None, None, :, :]
            score_map = F.interpolate(
                score_map,
                size=(config.image_size, config.image_size),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            score_map_np = cv2.GaussianBlur(score_map.cpu().numpy(), (5, 5), sigmaX=0)
            display_map = normalize_map(score_map_np)

            label = int(batch["label"].item())
            gt_mask = batch["mask"][0].numpy().astype(np.uint8)
            image_score = image_level_score(score_map, config.image_score_pooling, config.image_score_topk_ratio)

            image_labels.append(label)
            image_scores.append(image_score)
            pixel_labels.append(gt_mask.reshape(-1))
            pixel_scores.append(score_map_np.reshape(-1))
            predictions.append(
                {
                    "image_path": batch["image_path"][0],
                    "defect_type": batch["defect_type"][0],
                    "label": label,
                    "image_score": image_score,
                    "anomaly_map": score_map_np,
                    "gt_mask": gt_mask,
                    "display_map": display_map,
                }
            )
            progress.update()
        progress.close()

    image_labels_np = np.asarray(image_labels)
    image_scores_np = np.asarray(image_scores)
    pixel_labels_np = np.concatenate(pixel_labels)
    pixel_scores_np = np.concatenate(pixel_scores)

    image_threshold = float(np.quantile(image_scores_np[image_labels_np == 0], config.threshold_quantile))
    pixel_threshold = float(np.quantile(pixel_scores_np[pixel_labels_np == 0], config.threshold_quantile))

    metrics = {
        "image_AUROC": float(roc_auc_score(image_labels_np, image_scores_np)),
        "image_F1Score": best_f1_score(image_labels_np, image_scores_np),
        "pixel_AUROC": float(roc_auc_score(pixel_labels_np, pixel_scores_np)),
        "pixel_F1Score": best_f1_score(pixel_labels_np, pixel_scores_np),
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "threshold_quantile": config.threshold_quantile,
        "num_test_images": len(dataset),
    }

    progress = ProgressBar(len(predictions), f"Saving visualizations for {config.category}")
    for item in predictions:
        defect_type = item["defect_type"]
        image_name = Path(item["image_path"]).name
        pred_mask = (item["anomaly_map"] >= pixel_threshold).astype(np.uint8)
        save_visualization(
            item["image_path"],
            item["gt_mask"],
            item["display_map"],
            pred_mask,
            vis_dir / defect_type / image_name,
        )
        progress.update()
    progress.close()

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with prediction_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_path", "defect_type", "label", "image_score", "pred_label"],
        )
        writer.writeheader()
        for item in predictions:
            writer.writerow(
                {
                    "image_path": item["image_path"],
                    "defect_type": item["defect_type"],
                    "label": item["label"],
                    "image_score": item["image_score"],
                    "pred_label": int(item["image_score"] >= image_threshold),
                }
            )

    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved per-image predictions to {prediction_csv_path}")
    print(f"Saved visualizations to {vis_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A compact from-scratch PatchCore implementation for MVTec AD.")
    parser.add_argument("--phase", choices=["train", "test", "train_test"], default="train_test")
    parser.add_argument("--data-root", default="data/MVTecAD")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--output-dir", default="results/custom_patchcore")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--backbone", default="wide_resnet50_2.racm_in1k")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--sampling-ratio", type=float, default=0.1)
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument("--neighbor-aggregation", choices=["min", "mean"], default="min")
    parser.add_argument("--image-score-pooling", choices=["max", "mean", "topk_mean"], default="topk_mean")
    parser.add_argument("--image-score-topk-ratio", type=float, default=0.01)
    parser.add_argument("--threshold-quantile", type=float, default=0.98)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    config = PatchCoreConfig(
        data_root=args.data_root,
        category=args.category,
        output_dir=args.output_dir,
        backbone=args.backbone,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampling_ratio=args.sampling_ratio,
        num_neighbors=args.num_neighbors,
        neighbor_aggregation=args.neighbor_aggregation,
        image_score_pooling=args.image_score_pooling,
        image_score_topk_ratio=args.image_score_topk_ratio,
        threshold_quantile=args.threshold_quantile,
        device=args.device,
        seed=args.seed,
    )

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    if args.phase in {"train", "train_test"}:
        checkpoint_path = train(config)
    if args.phase in {"test", "train_test"}:
        if checkpoint_path is None:
            checkpoint_path = Path(args.output_dir) / args.category / "custom_patchcore_memory_bank.pt"
        evaluate(checkpoint_path)


if __name__ == "__main__":
    main()
