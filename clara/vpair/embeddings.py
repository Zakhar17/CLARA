from __future__ import annotations

from typing import Iterable

import numpy as np

from clara.vpair.embedding_config import LAYER_TO_DIM


def get_embeddings_for_layers(
    embeddings: np.ndarray,
    layers: Iterable[int],
    *,
    layer_to_dim: dict[int, int] | None = None,
) -> np.ndarray:
    """Select embedding sub-dimensions corresponding to specific hooked CNN layers.

    The demo pipeline concatenates per-layer pooled features into one long vector.
    This helper slices the concatenation according to `layer_to_dim`.

    Args:
        embeddings: array of shape (N, D_total)
        layers: layer indices to keep (order preserved as given)
        layer_to_dim: mapping layer_index -> dimension. Defaults to `clara.vpair.embedding_config.LAYER_TO_DIM`.

    Returns:
        array of shape (N, sum(dim[layer] for layer in layers))
    """
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must have shape (N, D), got {embeddings.shape}")

    if layer_to_dim is None:
        layer_to_dim = LAYER_TO_DIM

    layers_list = list(layers)
    invalid_layers = [layer for layer in layers_list if layer not in layer_to_dim]
    if invalid_layers:
        raise ValueError(f"Layers {invalid_layers} are not present in the layer_to_dim mapping.")

    layer_start_indices: dict[int, int] = {}
    current_index = 0
    for layer in sorted(layer_to_dim.keys()):
        layer_start_indices[layer] = current_index
        current_index += int(layer_to_dim[layer])

    selected_columns: list[int] = []
    for layer in layers_list:
        start = layer_start_indices[layer]
        dim = int(layer_to_dim[layer])
        selected_columns.extend(range(start, start + dim))

    return embeddings[:, selected_columns]


def normalize_rows(arr: np.ndarray) -> np.ndarray:
    """L2-normalize each row (safe for zero vectors)."""
    arr = np.asarray(arr)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms
