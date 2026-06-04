from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import BallTree


@dataclass(frozen=True)
class IterativeCoverageConstrainedIForestResult:
    landmark_indices: list[int]
    landmark_scores: list[float]
    landmark_iterations: list[int]
    uncovered_counts: list[int]


def select_iterative_coverage_constrained_iforest(
    coords_xy: np.ndarray,
    embeddings: np.ndarray,
    epsilon_cover: float,
    *,
    epsilon_exclude: Optional[float] = None,
    gain_unit: Literal["buildings", "images"] = "images",
    delta: float = 0.05,
    tau: float = 0.9,
    contamination: float = 0.01,
    random_state: Optional[int] = 0,
    n_estimators: int = 100,
    max_landmarks: Optional[int] = None,
    min_gain_abs: int = 1,
    debug: bool = False,
    add_log_norm: bool = False,
    add_bbox_area: bool = False,
    bbox_area: Optional[np.ndarray] = None,
) -> IterativeCoverageConstrainedIForestResult:
    coords_xy = np.asarray(coords_xy, dtype=np.float64)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if coords_xy.ndim != 2 or coords_xy.shape[1] != 2:
        raise ValueError(f"coords_xy must have shape (N, 2), got {coords_xy.shape}.")
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must have shape (N, D), got {embeddings.shape}.")
    if coords_xy.shape[0] != embeddings.shape[0]:
        raise ValueError(
            f"coords_xy and embeddings must have the same number of rows, got {coords_xy.shape[0]} vs {embeddings.shape[0]}."
        )
    if epsilon_cover < 0:
        raise ValueError("epsilon_cover must be >= 0.")

    epsilon_exclude_val = float(epsilon_cover) if epsilon_exclude is None else float(epsilon_exclude)
    if epsilon_exclude_val < 0:
        raise ValueError("epsilon_exclude must be >= 0.")
    if epsilon_exclude_val > epsilon_cover:
        raise ValueError("epsilon_exclude must be <= epsilon_cover.")
    if gain_unit not in {"buildings", "images"}:
        raise ValueError(f"gain_unit must be 'buildings' or 'images', got {gain_unit!r}.")
    if not (0 <= delta < 1):
        raise ValueError("delta must be in [0, 1).")
    if not (0 <= tau <= 1):
        raise ValueError("tau must be in [0, 1].")
    if not (0 < contamination < 0.5):
        raise ValueError("contamination must be in (0, 0.5).")
    if n_estimators < 1:
        raise ValueError("n_estimators must be >= 1.")
    if max_landmarks is not None and max_landmarks < 1:
        raise ValueError("max_landmarks must be >= 1 when provided.")
    if min_gain_abs < 1:
        raise ValueError("min_gain_abs must be >= 1.")

    n = int(coords_xy.shape[0])
    if n == 0:
        return IterativeCoverageConstrainedIForestResult([], [], [], [])

    unique_coords, group_ids, group_sizes = np.unique(coords_xy, axis=0, return_inverse=True, return_counts=True)
    n_groups = int(unique_coords.shape[0])
    group_tree = BallTree(unique_coords, metric="euclidean")

    if debug:
        print(
            "[IterativeCoverageConstrainedIForest] start:"
            f" n_objects={n}, n_groups={n_groups},"
            f" epsilon_cover={epsilon_cover}, epsilon_exclude={epsilon_exclude_val},"
            f" gain_unit={gain_unit}, delta={delta}, tau={tau},"
            f" contamination={contamination}, n_estimators={n_estimators},"
            f" max_landmarks={max_landmarks}, min_gain_abs={min_gain_abs}"
        )

    use_extra_features = bool(add_log_norm or add_bbox_area)
    norms_safe = None
    extra_columns = None
    if use_extra_features:
        norms = np.linalg.norm(embeddings, axis=1).astype(np.float64)
        norms_safe = norms.copy()
        norms_safe[norms_safe == 0] = 1.0

        extra_cols = []
        if add_log_norm:
            extra_cols.append(np.log1p(norms_safe).astype(np.float64))
        if add_bbox_area:
            if bbox_area is None:
                raise ValueError("bbox_area must be provided when add_bbox_area=True.")
            bbox_area_arr = np.asarray(bbox_area, dtype=np.float64)
            if bbox_area_arr.shape != (n,):
                raise ValueError(f"bbox_area must have shape ({n},), got {bbox_area_arr.shape}.")
            bbox_area_arr = np.clip(bbox_area_arr, 0.0, None)
            extra_cols.append(bbox_area_arr)

        extra_columns = []
        for col in extra_cols:
            mean = float(np.mean(col))
            std = float(np.std(col))
            if std == 0:
                std = 1.0
            extra_columns.append(((col - mean) / std).astype(np.float32))

    def build_iforest_features(building_indices: np.ndarray) -> np.ndarray:
        X = embeddings[building_indices]
        if not use_extra_features:
            return X
        X = X.copy()
        X /= norms_safe[building_indices].astype(np.float32)[:, None]
        X_extras = np.column_stack([col[building_indices] for col in extra_columns]).astype(np.float32)
        return np.concatenate([X, X_extras], axis=1)

    covered_groups = np.zeros(n_groups, dtype=bool)
    excluded_groups = np.zeros(n_groups, dtype=bool)

    landmark_indices: list[int] = []
    landmark_scores: list[float] = []
    landmark_iterations: list[int] = []
    uncovered_counts: list[int] = []

    def uncovered_buildings_count() -> int:
        return int(np.sum(group_sizes[~covered_groups], dtype=np.int64))

    def group_gain_abs(neighbor_groups: np.ndarray) -> int:
        uncovered_mask = ~covered_groups[neighbor_groups]
        if gain_unit == "images":
            return int(np.count_nonzero(uncovered_mask))
        return int(np.sum(group_sizes[neighbor_groups[uncovered_mask]], dtype=np.int64))

    def group_gain_frac(neighbor_groups: np.ndarray, gain_abs_val: int) -> float:
        if neighbor_groups.size == 0:
            return 0.0
        if gain_unit == "images":
            denom = int(neighbor_groups.size)
        else:
            denom = int(np.sum(group_sizes[neighbor_groups], dtype=np.int64))
        if denom <= 0:
            return 0.0
        return float(gain_abs_val) / float(denom)

    iteration = 0
    while True:
        uncovered_counts.append(uncovered_buildings_count())
        if uncovered_counts[-1] == 0:
            if debug:
                print(f"[IterativeCoverageConstrainedIForest] stop: fully covered at iter={iteration}")
            break
        if max_landmarks is not None and len(landmark_indices) >= int(max_landmarks):
            if debug:
                print(f"[IterativeCoverageConstrainedIForest] stop: max_landmarks reached at iter={iteration}")
            break

        eligible_groups = np.flatnonzero(~excluded_groups)
        if eligible_groups.size == 0:
            if debug:
                print(f"[IterativeCoverageConstrainedIForest] stop: no eligible groups at iter={iteration}")
            break

        eligible_buildings_mask = ~excluded_groups[group_ids]
        eligible_building_idx = np.flatnonzero(eligible_buildings_mask)
        if eligible_building_idx.size == 0:
            if debug:
                print(f"[IterativeCoverageConstrainedIForest] stop: no eligible buildings at iter={iteration}")
            break

        X = build_iforest_features(eligible_building_idx)
        forest = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=n_estimators,
        )
        forest.fit(X)
        scores = forest.decision_function(X).astype(np.float64)

        eligible_groups_by_building = group_ids[eligible_building_idx]
        order = np.lexsort((scores, eligible_groups_by_building))
        building_sorted = eligible_building_idx[order]
        groups_sorted = eligible_groups_by_building[order]
        scores_sorted = scores[order]

        rep_groups, first_pos = np.unique(groups_sorted, return_index=True)
        rep_building_idx = building_sorted[first_pos]
        rep_scores = scores_sorted[first_pos]

        rep_coords = unique_coords[rep_groups]
        neighbor_groups_by_rep = group_tree.query_radius(rep_coords, r=epsilon_cover)

        gain_abs = np.zeros(rep_groups.shape[0], dtype=np.int64)
        gain_frac = np.zeros(rep_groups.shape[0], dtype=np.float64)
        for idx, neighbor_groups in enumerate(neighbor_groups_by_rep):
            gain_abs_val = group_gain_abs(neighbor_groups)
            gain_abs[idx] = gain_abs_val
            gain_frac[idx] = group_gain_frac(neighbor_groups, gain_abs_val)

        g_best = int(np.max(gain_abs)) if gain_abs.size else 0
        if g_best < min_gain_abs:
            if debug:
                uncovered_groups = int(np.count_nonzero(~covered_groups))
                print(
                    f"[IterativeCoverageConstrainedIForest] stop: insufficient gain at iter={iteration}"
                    f" (g_best={g_best} < min_gain_abs={min_gain_abs},"
                    f" uncovered_buildings={uncovered_counts[-1]}, uncovered_groups={uncovered_groups})"
                )
            break

        threshold = float(1.0 - delta) * float(g_best)
        in_gain_pool = gain_abs.astype(np.float64) >= threshold
        if not np.any(in_gain_pool):
            if debug:
                print(f"[IterativeCoverageConstrainedIForest] stop: empty feasible pool at iter={iteration}")
            break

        feasible_idx = np.flatnonzero(in_gain_pool)
        max_gain_frac = float(np.max(gain_frac[feasible_idx])) if feasible_idx.size else 0.0
        tau_gate_enabled = False
        if max_gain_frac >= float(tau):
            tau_gate_enabled = True
            tau_idx = feasible_idx[gain_frac[feasible_idx] >= float(tau)]
            if tau_idx.size == 0:
                if debug:
                    print(f"[IterativeCoverageConstrainedIForest] stop: empty tau pool at iter={iteration}")
                break
            feasible_idx = tau_idx

        chosen_pos = int(feasible_idx[int(np.argmin(rep_scores[feasible_idx]))])
        chosen_group = int(rep_groups[chosen_pos])
        chosen_building = int(rep_building_idx[chosen_pos])
        chosen_score = float(rep_scores[chosen_pos])
        chosen_gain_abs = int(gain_abs[chosen_pos])
        chosen_gain_frac = float(gain_frac[chosen_pos])

        landmark_indices.append(chosen_building)
        landmark_scores.append(chosen_score)
        landmark_iterations.append(iteration)

        cover_groups = group_tree.query_radius(unique_coords[[chosen_group]], r=epsilon_cover)[0]
        newly_covered_groups = int(np.count_nonzero(~covered_groups[cover_groups]))
        covered_groups[cover_groups] = True

        if epsilon_exclude_val == epsilon_cover:
            excluded_groups[cover_groups] = True
        else:
            exclude_groups = group_tree.query_radius(unique_coords[[chosen_group]], r=epsilon_exclude_val)[0]
            excluded_groups[exclude_groups] = True

        if debug:
            uncovered_groups = int(np.count_nonzero(~covered_groups))
            eligible_groups_after = int(np.count_nonzero(~excluded_groups))
            print(
                f"[IterativeCoverageConstrainedIForest] iter={iteration}"
                f" uncovered_buildings={uncovered_counts[-1]} uncovered_groups={uncovered_groups}"
                f" eligible_groups={int(eligible_groups.size)} reps={int(rep_groups.size)}"
                f" g_best={g_best} G={int(in_gain_pool.sum())}"
                f" tau_gate={'on' if tau_gate_enabled else 'off'} max_g_frac={max_gain_frac:.3f}"
                f" chosen_gain_abs={chosen_gain_abs} chosen_g_frac={chosen_gain_frac:.3f}"
                f" chosen_score={chosen_score:.4f}"
                f" newly_covered_groups={newly_covered_groups} eligible_groups_after={eligible_groups_after}"
            )

        iteration += 1

    if debug:
        print(
            "[IterativeCoverageConstrainedIForest] done:"
            f" selected={len(landmark_indices)},"
            f" uncovered_buildings_final={uncovered_counts[-1] if uncovered_counts else 0},"
            f" uncovered_groups_final={int(np.count_nonzero(~covered_groups))}"
        )

    return IterativeCoverageConstrainedIForestResult(
        landmark_indices=landmark_indices,
        landmark_scores=landmark_scores,
        landmark_iterations=landmark_iterations,
        uncovered_counts=uncovered_counts,
    )
