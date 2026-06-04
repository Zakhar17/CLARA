from __future__ import annotations

# NOTE:
# These dimensions come from the specific YOLOv11n-seg backbone instrumentation used in the original demo.
# If you change the feature hook points, update this mapping accordingly.

LAYER_TO_DIM: dict[int, int] = {
    0: 16,
    1: 32,
    2: 64,
    3: 64,
    4: 128,
    5: 128,
    6: 128,
    7: 256,
    8: 256,
    9: 256,
    10: 256,
}

DEFAULT_LAYERS_USED = list(LAYER_TO_DIM.keys())

# From the previous paper's best-performing configuration:
DEFAULT_LANDMARK_LAYERS_S2D_MAX = [9, 6, 10]
DEFAULT_AGGREGATION = "max"
