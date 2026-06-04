#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract building-level embeddings from hooked YOLO segmentation layers."
    )
    parser.add_argument("--model", default="model/best.pt", help="YOLO segmentation checkpoint.")
    parser.add_argument("--images-dir", required=True, help="Directory containing input images.")
    parser.add_argument("--out-dir", required=True, help="Output directory for embeddings and metadata.")
    parser.add_argument(
        "--layers",
        default="0,1,2,3,4,5,6,7,8,9,10",
        help="Comma-separated YOLO module indices to hook.",
    )
    parser.add_argument(
        "--pool",
        choices=["avg", "max", "sum"],
        default="max",
        help="Pooling operation over the building mask region.",
    )
    parser.add_argument("--conf", type=float, default=0.5, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument(
        "--class-name",
        default=None,
        help="Optional class name to keep. By default all detected classes are used.",
    )
    parser.add_argument("--image-glob", default="*.png", help="Input image glob.")
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu, 0, cuda:0.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO

    layer_indices = parse_int_list(args.layers)
    image_paths = sorted(Path(args.images_dir).glob(args.image_glob))
    if not image_paths:
        raise FileNotFoundError(f"No images matched {args.image_glob!r} under {args.images_dir}")

    model = YOLO(args.model)
    modules = model.model.model
    hooks: list[torch.utils.hooks.RemovableHandle] = []
    captured: dict[int, torch.Tensor] = {}

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            captured[layer_idx] = tensor.detach()

        return hook

    for layer_idx in layer_indices:
        if layer_idx < 0 or layer_idx >= len(modules):
            raise ValueError(f"Layer index {layer_idx} is outside model module range 0..{len(modules)-1}")
        hooks.append(modules[layer_idx].register_forward_hook(make_hook(layer_idx)))

    def pool_region(feature_map: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feature = feature_map[0]
        resized = F.interpolate(
            mask[None, None].float(),
            size=feature.shape[-2:],
            mode="nearest",
        )[0, 0].bool()
        if not torch.any(resized):
            resized = torch.ones(feature.shape[-2:], dtype=torch.bool, device=feature.device)
        values = feature[:, resized]
        if args.pool == "avg":
            return values.mean(dim=1)
        if args.pool == "sum":
            return values.sum(dim=1)
        return values.max(dim=1).values

    rows: list[dict] = []
    embeddings: list[np.ndarray] = []
    building_id = 1

    try:
        for image_path in image_paths:
            captured.clear()
            result = model.predict(
                str(image_path),
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )[0]
            if result.boxes is None or len(result.boxes) == 0:
                continue
            if result.masks is None:
                raise RuntimeError("Segmentation masks are required for building embedding extraction.")

            boxes = result.boxes.xyxy.detach().cpu().numpy()
            confs = result.boxes.conf.detach().cpu().numpy()
            classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            masks = result.masks.data
            names = result.names or {}

            for det_idx, (box, conf, cls_id) in enumerate(zip(boxes, confs, classes, strict=True)):
                class_name = str(names.get(int(cls_id), int(cls_id)))
                if args.class_name is not None and class_name != args.class_name:
                    continue

                parts = []
                mask = masks[det_idx].to(next(iter(captured.values())).device)
                for layer_idx in layer_indices:
                    if layer_idx not in captured:
                        raise RuntimeError(f"Missing captured feature for layer {layer_idx}.")
                    parts.append(pool_region(captured[layer_idx], mask).detach().cpu().numpy())
                embedding = np.concatenate(parts).astype(np.float32)
                embeddings.append(embedding)
                rows.append(
                    {
                        "image": image_path.name,
                        "box_0": float(box[0]),
                        "box_1": float(box[1]),
                        "box_2": float(box[2]),
                        "box_3": float(box[3]),
                        "conf": float(conf),
                        "class_id": int(cls_id),
                        "class_name": class_name,
                        "building_id": int(building_id),
                    }
                )
                building_id += 1
    finally:
        for handle in hooks:
            handle.remove()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_arr = np.vstack(embeddings).astype(np.float32) if embeddings else np.empty((0, 0), dtype=np.float32)
    np.save(out_dir / "building_embeddings.npy", emb_arr)
    pd.DataFrame(rows).to_csv(out_dir / "building_embeddings_metadata.csv", index=False)
    print(f"Saved {emb_arr.shape[0]} embeddings to {out_dir}")


if __name__ == "__main__":
    main()
