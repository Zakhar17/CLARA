# CLARA

Official companion repository for:

**CLARA: Cross-View Landmark Acquisition, Retrieval, and Anchoring for Loosely Coupled INS Drift Correction in Edge-Deployed UAV Navigation**

CLARA is an edge-oriented visual anchoring layer for UAV navigation under degraded or unavailable GNSS. It builds a compact bank of object-level landmarks from reference imagery, verifies the next scheduled landmark against current UAV detections, and emits an accepted landmark identity and coordinate as a sparse map-tied update candidate for a downstream INS/localization backend.

![CLARA visual overview](assets/main_figure.jpg)

This repository contains:

- a multimodal building-to-building annotation agent for VPAIR image pairs,
- coverage-constrained landmark-bank construction,
- VPAIR path and embedding utilities,
- scripts for YOLO building-segmentation training, building-embedding extraction, and proxy layer evaluation,
- the YOLO segmentation model assets used by the scripts,
- compact numeric result tables reported in the article.

## Headline Results

On the calibrated VPAIR route replay reported in the article, the deployed CLARA route trigger obtained:

| Metric | Value |
| --- | ---: |
| Frame-level route-trigger accuracy | 0.812 |
| Eligible landmark-event recall | 0.723 |
| Non-landmark-frame rejection accuracy | 0.956 |
| False accepts per 100 non-landmark frames | 4.37 |
| Landmark descriptor dimension | 640 |
| Estimated descriptor storage per 100 km | 0.28 MiB |

Additional article tables are provided under [`paper_results/`](paper_results/).

## Repository Structure

```text
CLARA/
  assets/
    main_figure.jpg
  clara/
    annotation_agent/      # Building-to-building annotation agent
    landmarks/             # Coverage-constrained landmark selection
    utils/                 # Shared helper utilities
    vpair/                 # VPAIR paths, coordinates, and embedding slicing
  scripts/
    train_yolo_segmentation.py
    extract_building_embeddings.py
    evaluate_embedding_layers_proxy.py
  model/
    best.pt
    yolo11-seg.yaml
    yolo11-seg_modified.yaml
  paper_results/
    annotation_agent_configuration.md
    annotation_quality.md
    dense_vpr_comparison.md
    final_route_metrics.md
    landmark_bank_summary.md
    split_summary.md
```

## Setup

Python 3.12 is recommended.

Using `uv`:

```bash
uv python pin 3.12
uv venv
uv sync
```

For YOLO training or embedding extraction, install the vision extra:

```bash
uv sync --extra vision
```

Using `pip`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For YOLO training or embedding extraction with `pip`:

```bash
pip install -r requirements-vision.txt
```

Create a local environment file when running the annotation agent:

```bash
cp .env.example .env
```

Set:

- `OPENAI_API_KEY` for the multimodal annotation model,
- `VPAIR_DATA_ROOT` for the VPAIR dataset root,
- `VPAIR_ARTIFACTS_ROOT` for derived building metadata, embeddings, and agent outputs.

Expected VPAIR dataset layout:

```text
VPAIR_DATA_ROOT/
  queries/
  reference_views/
  poses_with_labels.csv
```

Expected derived artifact names:

```text
VPAIR_ARTIFACTS_ROOT/
  drone_building_embeddings.npy
  drone_building_embeddings_metadata.csv
  satellite_building_embeddings.npy
  satellite_building_embeddings_metadata.csv
```

## Building Annotation Agent

The annotation agent receives a paired UAV query image and satellite/reference image with building boxes and visible building IDs. It can inspect cropped regions and then emits a strict Pydantic schema:

```python
class Match(BaseModel):
    satellite_building_id: int | Literal["NOT_VISIBLE"] | None
    confidence: float

class DroneBuildingAnnotation(BaseModel):
    drone_building_id: int
    exact_matching_satellite_building: Match
    non_exact_matching_satellite_buildings: list[Match] | None

class Building2BuildingAnnotations(BaseModel):
    annotations: list[DroneBuildingAnnotation]
```

Run on one or more VPAIR frame IDs:

```bash
uv run python -m clara.annotation_agent.run_agent 00001 00010 \
  --model gpt-5.2 \
  --reasoning-effort low \
  --final-reasoning-effort medium \
  --max-tool-calls 10
```

The command prints the structured JSON output and writes local execution records under the configured annotation output directory unless `--no-trace` is provided.

## Landmark-Bank Construction

The coverage-constrained selector balances territorial coverage, minimum separation, and embedding distinctiveness.

```python
from clara.landmarks import select_iterative_coverage_constrained_iforest

result = select_iterative_coverage_constrained_iforest(
    coords_xy=coords_xy,
    embeddings=embeddings,
    epsilon_cover=20,
    epsilon_exclude=5,
    delta=0.7,
    tau=0.6,
    gain_unit="images",
    random_state=42,
)

landmark_indices = result.landmark_indices
```

The method note is available at [`clara/landmarks/coverage_constrained_iforest.md`](clara/landmarks/coverage_constrained_iforest.md).

## Scripts

Train or fine-tune the YOLO segmentation model:

```bash
uv run python scripts/train_yolo_segmentation.py \
  --model model/yolo11-seg_modified.yaml \
  --data /path/to/data.yaml \
  --epochs 100 \
  --imgsz 640
```

Extract building-level embeddings:

```bash
uv run python scripts/extract_building_embeddings.py \
  --model model/best.pt \
  --images-dir "$VPAIR_DATA_ROOT/reference_views" \
  --out-dir data/processed/satellite_buildings \
  --layers 0,1,2,3,4,5,6,7,8,9,10 \
  --pool max
```

Evaluate simple same-route proxy metrics for layer subsets:

```bash
uv run python scripts/evaluate_embedding_layers_proxy.py \
  --sat-emb "$VPAIR_ARTIFACTS_ROOT/satellite_building_embeddings.npy" \
  --drone-emb "$VPAIR_ARTIFACTS_ROOT/drone_building_embeddings.npy" \
  --sat-meta "$VPAIR_ARTIFACTS_ROOT/satellite_building_embeddings_metadata.csv" \
  --drone-meta "$VPAIR_ARTIFACTS_ROOT/drone_building_embeddings_metadata.csv" \
  --layers 6,9,10 \
  --layers all
```

## Model Assets

The `model/` folder contains:

- `best.pt`: YOLO segmentation checkpoint for building instances,
- `yolo11-seg.yaml`: base YOLO segmentation configuration,
- `yolo11-seg_modified.yaml`: modified configuration used by the scripts.

## Data Sources

The VPAIR dataset is available from the official VPAIR repository:

- https://github.com/AerVisLoc/vpair

The building-segmentation training corpus referenced in the article is the Roboflow Universe Buildings Instance Segmentation dataset:

- https://universe.roboflow.com/roboflow-universe-projects/buildings-instance-segmentation

## Citation

```bibtex
@article{ostrovskyi2026clara,
  title = {CLARA: Cross-View Landmark Acquisition, Retrieval, and Anchoring for Loosely Coupled INS Drift Correction in Edge-Deployed UAV Navigation},
  author = {Ostrovskyi, Zakhar and Barmak, Oleksander and Radiuk, Pavlo},
  year = {2026}
}
```

## License

This repository is released under the Apache License 2.0. See [`LICENSE`](LICENSE).
