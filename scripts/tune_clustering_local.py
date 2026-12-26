import sys
import json
import logging
from pathlib import Path
from itertools import product
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiment import load_real_alerts_with_gt
from src.preprocessing.preprocessor import AlertPreprocessor
from src.clustering.temporal_clustering import TemporalClustering
from src.evaluation.metrics import ClusteringEvaluator
from src.pipeline import AlertPipeline

logging.getLogger().setLevel(logging.WARNING)

run_dir = Path(sys.argv[1])

# 1. Load benchmark
gt_events = json.loads(
    (run_dir / "live_ground_truth.json").read_text()
)

df = load_real_alerts_with_gt(
    run_dir / "live_alerts.json",
    run_dir / "live_ground_truth.json"
).reset_index(drop=True)

truth = df["ground_truth_incident_id"].astype(str).to_numpy()

expected = {str(e["incident_id"]) for e in gt_events}
missing = expected - set(truth)

print("Total alerts:", len(df))
print("Expected incidents:", len(expected))
print("\nAlerts per incident:")
print(pd.Series(truth).value_counts())

if not expected or missing:
    raise SystemExit(
        f"Check Ground Truth. Incidents without alerts: {missing}"
    )

gt = np.asarray(
    AlertPipeline._encode_labels(
        df["ground_truth_incident_id"]
    )
)

# 2. Compute MiniLM embeddings only once
prep = AlertPreprocessor()
prep.preprocess(df)

if not prep.use_sentence_transformer:
    raise SystemExit("MiniLM unavailable. Check installation.")

embeddings = prep.compute_embeddings(prep.texts)

evaluator = ClusteringEvaluator()

# 3. Hyperparameter grid
alphas = [0.15, 0.25, 0.40, 0.55, 0.70, 0.85]
taus = [None, 30, 60, 120]
sizes = [2, 3, 4, 5, 6]
samples = [1, 2, 3]
thresholds = [0.0, 0.25, 0.40, 0.55]

rows = []
predictions = {}

# 4. Grid search
for alpha, tau in product(alphas, taus):

    distance = prep.compute_combined_distance_matrix(
        embeddings=embeddings,
        timestamps=prep.timestamps,
        alpha=alpha,
        tau_seconds=tau
    )

    for size, sample, threshold in product(
        sizes, samples, thresholds
    ):
        if size > len(df) or sample > size:
            continue

        clusterer = TemporalClustering(
            min_cluster_size=size,
            min_samples=sample,
            noise_reassign_threshold=threshold
        )

        clusterer.fit(distance)
        pred = clusterer.labels_.copy()

        metrics = evaluator.evaluate_clustering(
            predicted_labels=pred,
            ground_truth_labels=gt
        )

        # ARI on all alerts, including noise
        ari_all = adjusted_rand_score(gt, pred)

        # Count incidents detected by strict majority
        detected = set()

        for cid in set(pred) - {-1}:
            values = truth[pred == cid]
            label, count = Counter(values).most_common(1)[0]

            if label in expected and count > len(values) / 2:
                detected.add(label)

        strict_recall = len(detected) / len(expected)

        # Treat unclustered alerts as requiring manual review
        effective_reduction = 100 * (
            1 - (metrics.n_clusters + metrics.n_noise) / len(df)
        )

        proposal_pass = (
            metrics.incident_recall >= 0.95
            and metrics.adjusted_rand_index >= 0.80
            and 75 <= metrics.alert_reduction_rate <= 90
        )

        robust_pass = (
            proposal_pass
            and strict_recall >= 0.95
            and ari_all >= 0.80
            and 75 <= effective_reduction <= 90
        )

        trial = len(rows)
        predictions[trial] = pred

        rows.append({
            "trial": trial,
            "alpha": alpha,
            "tau": "auto" if tau is None else tau,
            "tau_used": prep.last_tau_seconds,
            "min_cluster_size": size,
            "min_samples": sample,
            "noise_threshold": threshold,
            "recall": metrics.incident_recall,
            "strict_recall": strict_recall,
            "ari": metrics.adjusted_rand_index,
            "ari_all": ari_all,
            "precision": metrics.incident_precision,
            "reduction": metrics.alert_reduction_rate,
            "effective_reduction": effective_reduction,
            "clusters": metrics.n_clusters,
            "noise": metrics.n_noise,
            "proposal_pass": proposal_pass,
            "robust_pass": robust_pass
        })

    print(f"Finished alpha={alpha}, tau={tau}")

# 5. Rank results
result = pd.DataFrame(rows).sort_values(
    by=[
        "robust_pass",
        "proposal_pass",
        "strict_recall",
        "ari_all",
        "ari",
        "precision",
        "noise"
    ],
    ascending=[
        False, False, False, False,
        False, False, True
    ]
)

result.to_csv(
    run_dir / "tuning_results.csv",
    index=False
)

best = result.iloc[0]

best.to_frame("value").to_csv(
    run_dir / "best_config.csv"
)

print("\n=== TOP 10 CONFIGURATIONS ===")
print(result.head(10).round(4).to_string(index=False))

print("\n=== BEST CONFIGURATION ===")
print(best.to_string())

# 6. Show incorrect clustering cases
best_pred = predictions[int(best["trial"])]

table = pd.crosstab(
    pd.Series(truth, name="ground_truth"),
    pd.Series(best_pred, name="predicted_cluster")
)

table.to_csv(run_dir / "cluster_mapping.csv")

print("\n=== CLUSTER MAPPING ===")
print(table)

print("\nSaved:", run_dir / "tuning_results.csv")
