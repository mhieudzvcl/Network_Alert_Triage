"""Synthetic behavior checks, independent of project benchmark labels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.clustering.incident_refinement import refine_incidents

times = [0, 1, 10, 11, 10, 10, 120, 400]
df = pd.DataFrame({
    "timestamp": [(pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(seconds=t)).isoformat()
                  for t in times],
    "alert_name": ["DatabaseDown", "APIError", "WebError", "WebDown",
                   "ContainerHighCPU", "ContainerHighMemory", "ContainerHighCPU", "Info"],
    "instance": ["database", "api", "web", "web", "gateway", "gateway", "gateway", "other"],
    "severity": ["critical"] * 7 + ["info"]
})
# DB incident split across two seeds; CPU and memory incorrectly share a seed;
# second CPU incident is an actionable singleton; unrelated info is noise.
seed = [0, 0, 1, 1, 2, 2, -1, -1]
dist = np.full((8, 8), .2)
np.fill_diagonal(dist, 0)
out = refine_incidents(seed, df, dist, gap_seconds=20, max_span_seconds=60, max_distance=.55)
assert len(set(out[:4])) == 1, out
assert out[4] != out[5] and out[4] != out[0] and out[5] != out[0], out
assert out[6] >= 0 and out[6] != out[4], out
assert out[7] == -1, out
# Changing arbitrary ground truth values has no effect.
df["ground_truth_incident_id"] = ["a", "b", "a", "b", "a", "b", "a", "b"]
assert np.array_equal(out, refine_incidents(seed, df, dist, gap_seconds=20,
    max_span_seconds=60, max_distance=.55))
print("PASS: merge, resource separation, actionable singleton, noise, and GT isolation")
