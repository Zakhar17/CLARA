# Iterative Coverage-Constrained Landmark Selection with Recomputed IsolationForest

## Problem Setting

We are given a set of candidate landmark objects (e.g., buildings) with:

- A 2D coordinate `x_i ∈ R^2` for each object `i` (e.g., local meters, lon/lat degrees, or any Euclidean proxy).
- An embedding vector `e_i ∈ R^D` capturing appearance/semantics.

Goal: select a set of landmarks `S` that are:

1. **Distinctive** in embedding space (easy to recognize and less confusable), and
2. **Well distributed** spatially, such that the selected landmarks provide good coverage along a trajectory/area,
3. Without selecting redundant landmarks that are too close to each other.

The baseline approach in this repository selected landmarks by repeatedly taking embedding outliers and then removing all points within a single radius. This can force low-quality landmarks at the edges of the remaining uncovered region and can cause one cluster to dominate the selection.

This document describes a modified method that explicitly decouples **coverage**, **redundancy avoidance**, and **distinctiveness**, while keeping the algorithm practical to run in an interactive demo.

## Key Design Decisions

### 1) Decouple Coverage and Exclusion Radii

We use two radii:

- `epsilon_cover`: a **coverage radius**. Selecting a landmark covers all objects within this radius.
- `epsilon_exclude`: an **exclusion radius**. Objects within this radius become ineligible to be selected as future landmarks.

Rationale:

- Using only one radius conflates two different concepts:
  - "This area is already covered" (coverage objective), and
  - "This point is too close / redundant to select" (diversity objective).
- In practice, we often want `epsilon_exclude < epsilon_cover`:
  - A landmark can cover a large neighborhood (`epsilon_cover`) while we still allow selecting another landmark slightly further away (outside `epsilon_exclude`) if it improves coverage of remaining uncovered parts.

Alternative considered:

- **Single radius** for both coverage and exclusion. This is simpler but can cause forced selection of poor landmarks when a large coverage ball leaves small uncovered fragments near boundaries.

### 2) Track Two States: Covered vs Excluded

We maintain:

- `covered`: whether an object is already covered by at least one selected landmark (within `epsilon_cover`).
- `excluded`: whether an object is forbidden to be selected as a landmark (within `epsilon_exclude` of an already selected landmark).

Rationale:

- This avoids the failure mode where a point that is "covered" (already within `epsilon_cover` of a landmark) is incorrectly treated as "cannot be selected", even though selecting it might cover additional currently-uncovered areas.

### 3) Recompute Distinctiveness at Each Iteration (IsolationForest)

At each selection step, we recompute distinctiveness scores using an `IsolationForest` fit on the **currently eligible** objects (not excluded).

Rationale:

- A global one-shot outlier score can cause rare clusters to dominate the landmark set.
- Recomputing on the current eligible set performs a form of "outlier peeling", encouraging the algorithm to spread landmarks more uniformly across embedding modes as the eligible pool changes.

Alternative considered:

- **Global** (fixed) distinctiveness scores. Pros: stable scores and cheaper. Cons: can overweight a single rare cluster and does not adapt as the set is reduced.

### 4) Reduce Candidates to One Representative Per Coordinate Group

In the demo pipeline, multiple buildings can share exactly the same coordinate (e.g., many detections per satellite image). For objects that share the same coordinate:

- The coverage neighborhood under `epsilon_cover` is identical.
- Therefore, `gain_abs` and `g_frac` (defined below) are identical.

We exploit this by selecting, per coordinate group, the **most distinctive** eligible object (lowest IsolationForest `decision_function`) as the representative candidate.

Rationale:

- Avoids redundant gain computation for multiple objects that are equivalent in coverage.
- Reduces candidate count by roughly the average number of objects per coordinate group.

Alternative considered:

- Keeping all objects as candidates. This is correct but wastes computation without changing the coverage-driven part of the decision.

### 5) Coverage-First Selection with an Epsilon-Constraint (No Lambda Tuning)

Instead of a weighted sum `gain + lambda * uniqueness`, we use a coverage constraint:

1. Compute coverage gains for each candidate.
2. Keep candidates whose gain is within a fraction `delta` of the best gain.
3. Within that pool, pick the most distinctive landmark.

Rationale:

- `lambda` is hard to interpret and typically dataset-dependent.
- `delta` is directly interpretable: "allow up to `delta` relative loss in coverage this step to choose a more distinctive landmark."

Alternative considered:

- Weighted sum with `lambda`. This works but is less interpretable and harder to tune reliably across scenes with varying density.

### 6) Novelty Gate to Prefer Non-Overlapping Placements When Available

Even among coverage-competitive candidates, we prefer landmarks that cover largely new territory.

We use:

- `gain_abs(i)`: marginal new coverage (absolute).
- `g_frac(i)`: fraction of the coverage neighborhood that is newly covered.

If there exists a candidate within the coverage-feasible pool whose `g_frac` exceeds `tau`, we restrict the pool to those candidates before choosing by distinctiveness.

Rationale:

- Early in selection, there usually exists a nearly non-overlapping placement; we want to exploit that to avoid selecting many landmarks in the same region.
- Later, once overlap becomes unavoidable, the gate naturally turns off and distinctiveness becomes the main discriminator inside the coverage-feasible pool.

## Coverage Gain Definitions

Let `C_cover(i)` denote the set of neighbors within `epsilon_cover` of candidate `i`.

Let `U` denote the uncovered set.

We define:

- `gain_abs(i) = |C_cover(i) ∩ U|` (or a weighted variant)
- `g_frac(i) = |C_cover(i) ∩ U| / |C_cover(i)|`

### Parameter: `gain_unit`

Dense regions can bias `gain_abs` if "coverage" is measured in raw object count. To control this bias, the method supports:

- `gain_unit="buildings"`:
  - `gain_abs` counts uncovered objects (buildings) directly.
  - Pros: maximizes object-level coverage quickly.
  - Cons: biased toward coordinate groups with many detections.

- `gain_unit="images"` (or more generally: unique coordinate groups):
  - `gain_abs` counts uncovered coordinate groups.
  - Pros: fairer distribution when some groups contain many objects.
  - Cons: may require more landmarks to cover all objects if density varies heavily.

In this repository, "images" corresponds to unique trajectory points where multiple buildings share one coordinate.

## Stopping Criteria

Introducing `epsilon_exclude` can otherwise lead to dense selections when `epsilon_exclude` is small. We therefore enforce progress:

- Stop when there is no candidate with `gain_abs >= min_gain_abs`.

This prevents adding landmarks that do not cover any new uncovered units.

Optional practical constraints:

- `max_landmarks`: hard cap on the number of selected landmarks.

## Final Method Summary

At each iteration:

1. Determine eligible objects (not excluded by `epsilon_exclude`).
2. Fit IsolationForest on eligible embeddings (optionally with extra features).
3. Reduce eligible objects to one representative per coordinate group (most distinctive in that group).
4. Compute coverage gains (`gain_abs`, `g_frac`) for each representative under `epsilon_cover`.
5. Form the coverage-feasible pool using `delta`.
6. If possible, enforce novelty using `tau`.
7. Select the most distinctive landmark among the remaining pool.
8. Update `covered` using `epsilon_cover` and `excluded` using `epsilon_exclude`.
9. Stop when fully covered or when no progress is possible.

## Pseudocode

```text
Inputs:
  coords[i]       : R^2 coordinates of each object i
  emb[i]          : embedding of each object i
  epsilon_cover   : coverage radius
  epsilon_exclude : exclusion radius (<= epsilon_cover)
  delta           : coverage tolerance in [0,1)
  tau             : novelty threshold in [0,1]
  gain_unit       : "buildings" or "images"

Precompute:
  group objects by identical coords -> groups g = 1..G
  group_coord[g], group_size[g]
  spatial index on group_coord for radius queries

State:
  covered_group[g]  = False
  excluded_group[g] = False
  S = empty list

While exists uncovered groups:
  Eligible buildings E = {i : not excluded_group[group(i)]}
  Fit IsolationForest on emb[E] and compute score[i] for i in E

  Representatives:
    for each group g not excluded:
      rep[g] = argmin_{i in group g ∩ E} score[i]

  For each representative group g:
    N = neighbors of group g within epsilon_cover
    if gain_unit == "images":
      gain_abs[g] = count of uncovered groups in N
      denom[g]    = |N|
    else:  # buildings
      gain_abs[g] = sum group_size[h] over uncovered h in N
      denom[g]    = sum group_size[h] over h in N
    g_frac[g] = gain_abs[g] / denom[g]

  g_best = max_g gain_abs[g]
  if g_best < min_gain_abs:
    break

  G = {g : gain_abs[g] >= (1-delta) * g_best}
  if max_{g in G} g_frac[g] >= tau:
    G = {g in G : g_frac[g] >= tau}

  Select:
    g* = argmin_{g in G} score[ rep[g] ]   # most distinctive
    S.append(rep[g*])

  Update:
    cover_neighbors   = neighbors(g*, epsilon_cover)
    exclude_neighbors = neighbors(g*, epsilon_exclude)
    covered_group[cover_neighbors] = True
    excluded_group[exclude_neighbors] = True

Return S
```
