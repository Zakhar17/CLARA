#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or fine-tune a YOLO segmentation model for building instances."
    )
    parser.add_argument(
        "--model",
        default="model/yolo11-seg_modified.yaml",
        help="YOLO model YAML or checkpoint path.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Ultralytics dataset YAML path.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default=None, help="Training device, e.g. 0, cpu, cuda:0.")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--project", default="runs/building-segmentation", help="Output project folder.")
    parser.add_argument("--name", default="yolo11n-seg-buildings", help="Run name.")
    parser.add_argument("--patience", type=int, default=50, help="Early-stopping patience.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow reusing an existing run folder.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    from ultralytics import YOLO

    model_path = Path(args.model)
    data_path = Path(args.data)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model = YOLO(str(model_path))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=args.project,
        name=args.name,
        patience=args.patience,
        exist_ok=args.exist_ok,
    )


if __name__ == "__main__":
    main()
