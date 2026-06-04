#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def parse_layers(value: str) -> tuple[int, ...] | None:
    value = value.strip().lower()
    if value in {"all", "full", "none"}:
        return None
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate simple same-route retrieval proxy metrics for embedding layer subsets."
    )
    parser.add_argument("--sat-emb", required=True, help="Satellite building embeddings .npy file.")
    parser.add_argument("--drone-emb", required=True, help="UAV/drone building embeddings .npy file.")
    parser.add_argument("--sat-meta", required=True, help="Satellite building metadata CSV.")
    parser.add_argument("--drone-meta", required=True, help="UAV/drone building metadata CSV.")
    parser.add_argument(
        "--layers",
        action="append",
        default=None,
        help="Layer subset, e.g. 6,9,10. May be repeated. Use all for the full descriptor.",
    )
    parser.add_argument("--conf-threshold", type=float, default=0.5, help="Minimum detection confidence.")
    parser.add_argument("--radius-frames", type=int, default=3, help="Frame radius counted as a hit.")
    parser.add_argument("--top-k", default="1,5", help="Comma-separated K values.")
    parser.add_argument("--max-queries", type=int, default=None, help="Optional query limit for quick runs.")
    parser.add_argument("--out-csv", default="paper_results/proxy_layer_metrics.csv", help="Output CSV path.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    import numpy as np
    import pandas as pd

    from clara.vpair.embeddings import get_embeddings_for_layers, normalize_rows

    sat_emb = np.load(args.sat_emb)
    drone_emb = np.load(args.drone_emb)
    sat_meta = pd.read_csv(args.sat_meta)
    drone_meta = pd.read_csv(args.drone_meta)

    sat_mask = sat_meta["conf"].astype(float) >= float(args.conf_threshold)
    drone_mask = drone_meta["conf"].astype(float) >= float(args.conf_threshold)
    sat_meta = sat_meta.loc[sat_mask].reset_index(drop=True)
    drone_meta = drone_meta.loc[drone_mask].reset_index(drop=True)
    sat_emb = sat_emb[sat_mask.to_numpy()]
    drone_emb = drone_emb[drone_mask.to_numpy()]

    if args.max_queries is not None:
        sat_meta = sat_meta.head(args.max_queries).reset_index(drop=True)
        sat_emb = sat_emb[: args.max_queries]

    def image_to_frame(series: pd.Series) -> np.ndarray:
        return (
            series.astype(str)
            .str.replace(".png", "", regex=False)
            .astype(int)
            .to_numpy()
        )

    sat_frames = image_to_frame(sat_meta["image"])
    drone_frames = image_to_frame(drone_meta["image"])
    top_ks = [int(item.strip()) for item in args.top_k.split(",") if item.strip()]
    layer_specs = [parse_layers(item) for item in (args.layers or ["6,9,10"])]

    rows = []
    for layers in layer_specs:
        sat_x = sat_emb if layers is None else get_embeddings_for_layers(sat_emb, layers)
        drone_x = drone_emb if layers is None else get_embeddings_for_layers(drone_emb, layers)
        sat_x = normalize_rows(sat_x)
        drone_x = normalize_rows(drone_x)
        scores = sat_x @ drone_x.T
        order = np.argsort(scores, axis=1)[:, ::-1]

        layer_name = "all" if layers is None else ",".join(str(x) for x in layers)
        row = {
            "layers": layer_name,
            "dim": int(sat_x.shape[1]),
            "queries": int(sat_x.shape[0]),
            "candidates": int(drone_x.shape[0]),
            "radius_frames": int(args.radius_frames),
            "conf_threshold": float(args.conf_threshold),
        }
        for k in top_ks:
            top = order[:, :k]
            hits = [
                bool(np.any(np.abs(drone_frames[top_i] - sat_frame) <= args.radius_frames))
                for top_i, sat_frame in zip(top, sat_frames, strict=True)
            ]
            row[f"top{k}_acc"] = float(np.mean(hits)) if hits else 0.0
        rows.append(row)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved proxy metrics to {out_path}")


if __name__ == "__main__":
    main()
