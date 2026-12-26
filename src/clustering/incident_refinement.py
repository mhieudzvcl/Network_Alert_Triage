"""Post-HDBSCAN incident refinement. No ground-truth metadata is used."""
from __future__ import annotations

import re
from collections import defaultdict
import numpy as np
import pandas as pd


def _lane(row):
    # Resource saturation alarms are intentionally isolated by resource and host.
    name = re.sub(r"[^a-z0-9]", "", str(row.get("alert_name", "")).lower())
    host = str(row.get("instance", "")).strip().lower()
    if "cpu" in name:
        return ("cpu", host)
    if any(x in name for x in ("memory", "ramusage", "oom")):
        return ("memory", host)
    return ("general", "")


def _actionable(row):
    severity = str(row.get("severity", "")).strip().lower()
    return _lane(row)[0] != "general" or severity in {
        "critical", "warning", "warn", "high", "error", "fatal",
        "emergency", "major", "p1", "p2", "p3", "page"
    }


def refine_incidents(labels, metadata, distance_matrix, *, gap_seconds=30.,
                     max_span_seconds=120., max_distance=0.65):
    """Split unsafe seeds, merge compatible seeds, preserve actionable singletons.

    Uses only alert name, instance, severity, event timestamps and hybrid distance.
    The gap and span limits are seconds; max_distance is a normalized mean distance.
    """
    df = metadata.reset_index(drop=True)
    labels = np.asarray(labels, dtype=int)
    d = np.asarray(distance_matrix, dtype=float)
    n = len(df)
    if len(labels) != n or d.shape != (n, n) or not np.isfinite(d).all():
        raise ValueError("Invalid labels/distance matrix")
    if not 0 < gap_seconds <= max_span_seconds or not 0 <= max_distance <= 1:
        raise ValueError("Invalid refinement thresholds")
    col = next((c for c in ("parsed_timestamp", "starts_at", "timestamp",
                            "startsAt", "created_at") if c in df), None)
    if col is None:
        raise ValueError("Missing timestamps")
    ts = pd.to_datetime(df[col], utc=True, format="mixed", errors="coerce")
    if ts.isna().any():
        raise ValueError("Invalid timestamp in refinement input")
    seconds = (ts - ts.min()).dt.total_seconds().to_numpy()
    lane = [_lane(row) for _, row in df.iterrows()]
    actionable = [_actionable(row) for _, row in df.iterrows()]

    # Start from HDBSCAN groups. Split mixed CPU/RAM clusters and long time gaps.
    seed = defaultdict(list)
    for i, label in enumerate(labels):
        # Every noise point is an independent candidate, never one big noise cluster.
        key = ("cluster", int(label)) if label >= 0 else ("noise", i)
        seed[(key, lane[i])].append(i)
    groups = []
    for members in seed.values():
        members.sort(key=lambda i: (seconds[i], i))
        chunk = []
        for i in members:
            if chunk and (seconds[i] - seconds[chunk[-1]] > gap_seconds or
                          seconds[i] - seconds[chunk[0]] > max_span_seconds):
                groups.append(chunk)
                chunk = []
            chunk.append(i)
        if chunk:
            groups.append(chunk)

    # Cached group-level mean distances (average linkage), updated after each merge.
    active = {j: np.asarray(g, dtype=int) for j, g in enumerate(groups)}
    sizes = {j: len(g) for j, g in active.items()}
    bounds = {j: (seconds[g].min(), seconds[g].max()) for j, g in active.items()}
    lanes = {j: lane[g[0]] for j, g in active.items()}
    pair = {}
    ids = list(active)
    for j, a in enumerate(ids):
        for b in ids[j+1:]:
            if lanes[a] == lanes[b]:
                pair[(a, b)] = float(d[np.ix_(active[a], active[b])].mean())

    def key(a, b):
        return min(a, b), max(a, b)

    while True:
        best = None
        for (a, b), mean in pair.items():
            if mean > max_distance:
                continue
            alo, ahi = bounds[a]
            blo, bhi = bounds[b]
            gap = max(0., blo - ahi, alo - bhi)
            span = max(ahi, bhi) - min(alo, blo)
            if gap <= gap_seconds and span <= max_span_seconds:
                candidate = (mean, gap, a, b)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            break
        _, _, a, b = best
        na, nb = sizes[a], sizes[b]
        new_pairs = {}
        for c in active:
            if c in (a, b) or lanes[c] != lanes[a]:
                continue
            new_pairs[key(a, c)] = (na * pair[key(a, c)] +
                                    nb * pair[key(b, c)]) / (na + nb)
        pair = {k: v for k, v in pair.items() if a not in k and b not in k}
        pair.update(new_pairs)
        active[a] = np.concatenate((active[a], active.pop(b)))
        sizes[a] += sizes.pop(b)
        alo, ahi = bounds[a]
        blo, bhi = bounds.pop(b)
        bounds[a] = (min(alo, blo), max(ahi, bhi))
        lanes.pop(b)

    out = np.full(n, -1, dtype=int)
    next_id = 0
    for members in sorted(active.values(), key=lambda g: (seconds[g].min(), g.min())):
        # A lone low-severity HDBSCAN noise point may remain noise.
        # A high-impact singleton is preserved for triage, not silently discarded.
        if len(members) == 1:
            i = int(members[0])
            if labels[i] < 0 and not actionable[i]:
                continue
        out[members] = next_id
        next_id += 1
    return out
