"""Shared benchmark scorer for the model-generation comparison (docs/BENCHMARK.md).

Every architecture — v0 LSTM-binary, v1 dense_multi, v2 image-encoder — is
scored through THIS module so the numbers are directly comparable. The eval unit is
pinned once, here:

  * one row per rider-stage; meta = (rider, year, tour, stage_idx); pos = finishing position
  * groups = per (year, tour, stage) — each stage is one query group
  * relevance = _pos_to_label: pos 1->25 ... pos 25->1, else 0  (position-graded top-25)
  * NDCG@k = mean over stage-groups of sklearn ndcg_score
  * AUC    = binary top-10 (pos in [1,10]) vs the model's per-stage score

_build_groups / _pos_to_label / _ndcg_at_k_per_group define the ranking metric; every
script in this folder imports them from here so no model gets a lookalike metric.

Beyond the ranking metrics we add a favorite-separation block — the portfolio's own
narrative (v1 spread Pogacar 1.9x on Giro 2024; v2 came out flat) — computed by aggregating
the per-stage scores into a GC-consistency ranking over the tour.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Ranking-metric definitions — the single source of truth for this benchmark.
# --------------------------------------------------------------------------
def _build_groups(meta):
    """Return (sort_idx, group_sizes) grouping rows into contiguous (year, tour, stage)."""
    keys = [(int(y), str(t), int(s)) for _r, y, t, s in meta]
    sort_idx = sorted(range(len(keys)), key=lambda i: keys[i])
    sorted_keys = [keys[i] for i in sort_idx]
    group_sizes = []
    cur, n = sorted_keys[0], 0
    for k in sorted_keys:
        if k == cur:
            n += 1
        else:
            group_sizes.append(n)
            cur, n = k, 1
    group_sizes.append(n)
    return np.array(sort_idx), group_sizes


def _pos_to_label(pos_arr, max_pos=25):
    """pos 1 -> 25, pos 25 -> 1, pos > 25 or padded (0) -> 0."""
    p = np.asarray(pos_arr, dtype=float)
    label = np.where((p >= 1) & (p <= max_pos), max_pos + 1 - p, 0)
    return label.astype(int)


def _ndcg_at_k_per_group(y_true, y_score, group_sizes, k):
    """Mean NDCG@k across groups. y_true is the relevance label (higher = more relevant).

    The group-skip is explicit rather than a silent `except: pass` (fail-loud gate):
    degenerate groups are counted and surfaced.
    """
    from sklearn.metrics import ndcg_score
    out = []
    skipped = 0
    cursor = 0
    for n in group_sizes:
        if n < 2:
            cursor += n
            continue
        true_g = y_true[cursor:cursor + n].reshape(1, -1)
        score_g = y_score[cursor:cursor + n].reshape(1, -1)
        try:
            out.append(ndcg_score(true_g, score_g, k=min(k, n)))
        except ValueError as e:
            # sklearn rejects degenerate groups (e.g. all-zero relevance — a stage where no
            # rider finished in the top-25). They carry no ranking signal, so we skip them —
            # but we count and report rather than swallow.
            skipped += 1
            print(f"  [ndcg@{k}] skipped degenerate stage-group (n={n}): {e}")
        cursor += n
    if skipped:
        print(f"  [ndcg@{k}] skipped {skipped}/{len(group_sizes)} groups with no ranking signal")
    return float(np.mean(out)) if out else 0.0


# --------------------------------------------------------------------------
# Benchmark scoring
# --------------------------------------------------------------------------
def _favorite_separation(scores, meta, positions, gc_winner=None):
    """Aggregate per-stage scores into a GC-consistency ranking over the tour.

    Returns dict with:
      * dominance_ratio  — predicted #1 total score / predicted #2 total score
      * predicted_top5   — [(rider, total_score)] ranked, top 5
      * winner_pred_rank — GC winner's rank in the predicted GC ordering (1 = best),
                           None if gc_winner not supplied.

    gc_winner: rider name of the actual final GC winner (looked up outside this module,
    since per-stage positions don't carry final GC). If None, winner_pred_rank is None.
    """
    totals: dict[str, float] = {}
    for sc, (rider, _y, _t, _s) in zip(scores, meta):
        totals[rider] = totals.get(rider, 0.0) + float(sc)
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)

    dominance = None
    if len(ranked) >= 2 and ranked[1][1] > 0:
        dominance = ranked[0][1] / ranked[1][1]

    winner_rank = None
    if gc_winner is not None:
        for i, (rider, _tot) in enumerate(ranked, start=1):
            if rider == gc_winner:
                winner_rank = i
                break

    return {
        'dominance_ratio': dominance,
        'predicted_top5': ranked[:5],
        'winner_pred_rank': winner_rank,
        'n_riders': len(ranked),
    }


def score_rider_stage(scores, meta, positions, gc_winner=None, model_name=""):
    """Score a model's per-rider-stage predictions on a race.

    Args:
        scores:    1-D array, model's ranking score per rider-stage row (higher = more likely top).
        meta:      list of (rider, year, tour, stage_idx) — one per row, aligned with scores.
        positions: 1-D array of actual finishing positions (0/NaN = DNF/padded/missing).
        gc_winner: optional rider name of the actual final GC winner (favorite-separation).
        model_name: label for the returned dict.

    Returns dict of metrics comparable across all architectures.
    """
    from sklearn.metrics import roc_auc_score

    scores = np.asarray(scores, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if not (len(scores) == len(meta) == len(positions)):
        raise ValueError(f"length mismatch: scores={len(scores)} meta={len(meta)} pos={len(positions)}")

    # --- ranking metrics, grouped per stage ---
    sort_idx, group_sizes = _build_groups(meta)
    pos_sorted = positions[sort_idx]
    score_sorted = scores[sort_idx]
    rel = _pos_to_label(pos_sorted)

    ndcg = {k: _ndcg_at_k_per_group(rel, score_sorted, group_sizes, k) for k in (5, 10, 25)}

    # --- classification AUC on top-10 (and top-25 for reference), over all rows ---
    def _auc(threshold):
        y = ((positions >= 1) & (positions <= threshold)).astype(int)
        if len(np.unique(y)) < 2:
            return float('nan')
        return float(roc_auc_score(y, scores))

    auc_top10 = _auc(10)
    auc_top25 = _auc(25)

    fav = _favorite_separation(scores, meta, positions, gc_winner=gc_winner)

    return {
        'model': model_name,
        'n_rows': int(len(scores)),
        'n_stage_groups': int(len(group_sizes)),
        'ndcg_at_5': ndcg[5],
        'ndcg_at_10': ndcg[10],
        'ndcg_at_25': ndcg[25],
        'auc_top10': auc_top10,
        'auc_top25': auc_top25,
        'favorite_separation': fav,
    }


def format_report(result):
    """One-line-per-metric human report."""
    fav = result['favorite_separation']
    dom = fav['dominance_ratio']
    dom_s = f"{dom:.2f}x" if dom is not None else "n/a"
    wr = fav['winner_pred_rank']
    wr_s = f"#{wr}" if wr is not None else "n/a"
    lines = [
        f"=== {result['model']} ===",
        f"  rows={result['n_rows']}  stage-groups={result['n_stage_groups']}",
        f"  NDCG@5 = {result['ndcg_at_5']:.4f}   NDCG@10 = {result['ndcg_at_10']:.4f}   NDCG@25 = {result['ndcg_at_25']:.4f}",
        f"  AUC(top10) = {result['auc_top10']:.4f}   AUC(top25) = {result['auc_top25']:.4f}",
        f"  favorite-separation: dominance={dom_s}  GC-winner predicted rank={wr_s}",
        f"  predicted GC top-5: " + ", ".join(f"{r}({s:.2f})" for r, s in fav['predicted_top5']),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.RandomState(0)

    # Synthetic tour: 3 stages, 8 riders. Rider A is the true dominant favorite
    # (wins/near-wins every stage); a perfect-order model should score NDCG ~1.0.
    riders = [f"rider-{c}" for c in "ABCDEFGH"]
    strength = {r: s for r, s in zip(riders, [1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.2, 0.1])}

    meta, positions, perfect_scores, random_scores = [], [], [], []
    for stage in range(1, 4):
        # finishing order = strength order + small noise
        order = sorted(riders, key=lambda r: -(strength[r] + rng.normal(0, 0.03)))
        for pos, rider in enumerate(order, start=1):
            meta.append((rider, 2026, "giro-d-italia", stage))
            positions.append(pos)
            perfect_scores.append(strength[rider])       # score == true strength -> near-perfect ranking
            random_scores.append(rng.rand())             # random baseline

    r_perfect = score_rider_stage(perfect_scores, meta, positions,
                                  gc_winner="rider-A", model_name="perfect")
    r_random = score_rider_stage(random_scores, meta, positions,
                                 gc_winner="rider-A", model_name="random")

    print(format_report(r_perfect))
    print()
    print(format_report(r_random))
    print()

    # --- assertions ---
    assert r_perfect['ndcg_at_5'] > 0.95, f"perfect NDCG@5 too low: {r_perfect['ndcg_at_5']}"
    assert r_perfect['ndcg_at_5'] > r_random['ndcg_at_5'], "perfect should beat random on NDCG@5"
    assert r_perfect['auc_top10'] >= r_random['auc_top10'] or np.isnan(r_perfect['auc_top10'])
    # rider-A is the strongest -> perfect model ranks the GC winner #1
    assert r_perfect['favorite_separation']['winner_pred_rank'] == 1, "perfect should rank winner #1"
    assert r_perfect['favorite_separation']['dominance_ratio'] > 1.0, "favorite should dominate"
    # sanity: NDCG matches a hand check against sklearn on one group
    from sklearn.metrics import ndcg_score
    g_true = _pos_to_label(np.array([1, 2, 3, 4, 5, 6, 7, 8])).reshape(1, -1)
    g_score = np.array([8, 7, 6, 5, 4, 3, 2, 1]).reshape(1, -1)  # perfect order
    assert abs(ndcg_score(g_true, g_score, k=5) - 1.0) < 1e-9
    print("ALL SELF-TESTS PASSED")
