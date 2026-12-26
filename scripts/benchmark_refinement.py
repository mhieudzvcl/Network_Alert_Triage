"""Calibrate refinement on an existing dataset, or evaluate a frozen config."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_experiment import load_real_alerts_with_gt, plot_comparison_chart
from src.clustering.incident_refinement import refine_incidents
from src.clustering.temporal_clustering import TemporalClustering
from src.pipeline import AlertPipeline, PipelineConfig
from src.preprocessing.preprocessor import AlertPreprocessor
from src.evaluation.metrics import ClusteringEvaluator

# Start with the existing, measured best HDBSCAN config (after timestamp fix).
BASE = dict(alpha=0.15, tau_seconds=60.0, min_cluster_size=2,
            min_samples=1, noise_reassign_threshold=0.25)


def quality(truth, expected, pred):
    pred = np.asarray(pred, dtype=int)
    table = pd.crosstab(pd.Series(truth, name="truth"),
                        pd.Series(pred, name="cluster"))
    truth = np.asarray(truth, dtype=str)
    expected = sorted(expected)
    clusters = sorted(set(pred) - {-1})
    n = len(pred)
    hits = set()
    for c in clusters:
        counts = table[c]
        if len(counts):
            k = str(counts.idxmax())
            if k in expected and counts.max() > counts.sum() / 2:
                hits.add(k)
    # One-to-one incident matching with IoU >= 0.5 (additional strict check).
    iou = np.zeros((len(expected), len(clusters)))
    for i, gt in enumerate(expected):
        actual = truth == gt
        for j, c in enumerate(clusters):
            p = pred == c
            union = np.count_nonzero(actual | p)
            if union:
                iou[i, j] = np.count_nonzero(actual & p) / union
    matched = 0
    if iou.size:
        row, col = linear_sum_assignment(-((iou >= .5).astype(float) * (len(expected) + 1) + iou))
        matched = int(np.sum(iou[row, col] >= .5))

    enc = AlertPipeline._encode_labels(pd.Series(truth))
    m = ClusteringEvaluator().evaluate_clustering(
        predicted_labels=pred.tolist(), ground_truth_labels=enc
    ).to_dict()
    strict = len(hits) / len(expected)
    ari_all = float(adjusted_rand_score(truth, pred))
    noise = int(np.count_nonzero(pred == -1))
    reduction_effective = 100 * (1 - (len(clusters) + noise) / n)
    recall_iou = matched / len(expected)
    # Reference implementation's recall may omit expected incidents absent in
    # collection; require coverage against ALL incident IDs, independently.
    proposal_pass = (m["incident_recall"] >= .95 and strict >= .95
                     and m["adjusted_rand_index"] > .80
                     and 75 <= m["alert_reduction_rate"] <= 90)
    robust_pass = (proposal_pass and ari_all > .80 and
                   75 <= reduction_effective <= 90 and recall_iou >= .95)
    return dict(recall=m["incident_recall"], strict_recall=strict,
                iou_recall=recall_iou, precision=m["incident_precision"],
                ari=m["adjusted_rand_index"], ari_all=ari_all,
                purity=m["clustering_purity"], nmi=m["normalized_mutual_info"],
                reduction=m["alert_reduction_rate"], effective_reduction=reduction_effective,
                clusters=len(clusters), noise=noise,
                proposal_pass=bool(proposal_pass), robust_pass=bool(robust_pass))


def save_mapping(df, pred, out):
    pd.crosstab(
        df["ground_truth_incident_id"].rename("ground_truth"),
        pd.Series(pred, name="predicted_cluster")
    ).to_csv(out / "cluster_mapping.csv")
    df.assign(predicted_cluster=pred).to_csv(out / "alert_assignments.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--config", type=Path)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    out = args.output_dir or args.run_dir / ("refinement_calibration" if args.calibrate else "refinement_verification")
    out.mkdir(parents=True, exist_ok=True)
    gt_path = args.run_dir / "live_ground_truth.json"
    data_path = args.run_dir / "live_alerts.json"
    df = load_real_alerts_with_gt(data_path, gt_path).reset_index(drop=True)
    if "is_root_cause" not in df:
        df["is_root_cause"] = False
    truth = df["ground_truth_incident_id"].astype(str).to_numpy()
    events = json.loads(gt_path.read_text(encoding="utf-8"))
    expected = {str(e["incident_id"]) for e in events}
    if not expected:
        raise ValueError("Ground truth contains no incident IDs")
    unexpected = set(truth) - expected - {"noise"}
    if unexpected:
        raise ValueError(f"Unexpected GT IDs: {unexpected}")
    missing = expected - set(truth)
    print(f"Alerts={len(df)}; expected incidents={len(expected)}; missing alerts for={sorted(missing)}")

    # Validate the timestamp fix and model before any experiments.
    features = df[[
        c for c in ("alert_id", "alert_name", "severity", "instance", "description",
                    "labels", "starts_at", "timestamp", "startsAt", "created_at")
        if c in df
    ]].copy()
    prep = AlertPreprocessor()
    if not prep.use_sentence_transformer:
        raise RuntimeError("SentenceTransformer unavailable; do not compare TF-IDF fallback as proposed model.")
    ts_col = next((c for c in ("starts_at", "timestamp", "startsAt", "created_at")
                   if c in features), None)
    if not ts_col or pd.to_datetime(features[ts_col], utc=True, format="mixed", errors="coerce").isna().any():
        raise RuntimeError("Missing or invalid raw timestamps.")
    meta = prep.preprocess(features)
    raw_ts = pd.to_datetime(features[ts_col], utc=True, format="mixed", errors="coerce")
    if not (raw_ts == meta["parsed_timestamp"]).all():
        raise RuntimeError("Preprocessor altered valid timestamp values; check mixed ISO parsing.")
    expected_seconds = (meta["parsed_timestamp"].max() - meta["parsed_timestamp"].min()).total_seconds()
    if meta["parsed_timestamp"].isna().any() or not np.isclose(
        np.ptp(prep.timestamps) / 1e9, expected_seconds, rtol=1e-6, atol=1e-6
    ):
        raise RuntimeError("Timestamp validation failed. Check the nanosecond fix.")
    embeddings = prep.compute_embeddings(prep.texts)
    if args.calibrate:
        base = BASE.copy()
    else:
        chosen = json.loads(args.config.read_text(encoding="utf-8"))
        base = {k: chosen[k] for k in BASE}
    matrix = prep.compute_combined_distance_matrix(
        embeddings, prep.timestamps, alpha=base["alpha"], tau_seconds=base["tau_seconds"]
    )
    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    seed = TemporalClustering(
        min_cluster_size=base["min_cluster_size"], min_samples=base["min_samples"],
        noise_reassign_threshold=base["noise_reassign_threshold"]
    ).fit(matrix, metadata=meta).labels_.copy()
    ablation = quality(truth, expected, seed)
    print("Original HDBSCAN:", json.dumps(ablation, ensure_ascii=False))

    if args.calibrate:
        rows = []
        best = None
        grid = [
            (gap, span, limit)
            for gap, span, limit in product(
                (10, 20, 30, 45, 60), (45, 60, 90, 120, 150, 180), (.35, .55, .75, .95)
            ) if gap <= span
        ]
        for i, (gap, span, limit) in enumerate(grid, 1):
            labels = refine_incidents(seed, meta, matrix, gap_seconds=gap,
                                      max_span_seconds=span, max_distance=limit)
            metrics = quality(truth, expected, labels)
            row = dict(gap_seconds=gap, max_span_seconds=span,
                       max_distance=limit, **metrics)
            rows.append(row)
            # Treat validation scores only as model selection, never inference.
            score = (int(metrics["robust_pass"]), int(metrics["proposal_pass"]),
                     min(metrics["strict_recall"], metrics["iou_recall"]),
                     metrics["ari_all"], metrics["effective_reduction"] >= 75,
                     metrics["precision"], -metrics["noise"])
            if best is None or score > best[0]:
                best = (score, row, labels.copy())
            if i % 20 == 0 or i == len(grid):
                print(f"Calibration {i}/{len(grid)}; best Recall={best[1]['strict_recall']:.4f}, ARI_all={best[1]['ari_all']:.4f}", flush=True)
        pd.DataFrame(rows).sort_values(
            ["robust_pass", "proposal_pass", "strict_recall", "ari_all"],
            ascending=False
        ).to_csv(out / "refinement_trials.csv", index=False)
        row = best[1]
        selected = dict(**base, gap_seconds=row["gap_seconds"],
                        max_span_seconds=row["max_span_seconds"],
                        max_distance=row["max_distance"])
        refined = best[2]
        (out / "frozen_config.json").write_text(json.dumps(selected, indent=2))
    else:
        selected = chosen
        refined = refine_incidents(seed, meta, matrix,
                                   gap_seconds=selected["gap_seconds"],
                                   max_span_seconds=selected["max_span_seconds"],
                                   max_distance=selected["max_distance"])
    (out / "config_used.json").write_text(json.dumps(selected, indent=2))
    final_metrics = quality(truth, expected, refined)
    pd.DataFrame([{"method":"HDBSCAN", **ablation},
                  {"method":"HDBSCAN + refinement", **final_metrics}]).to_csv(
        out / "ablation.csv", index=False
    )

    # Run actual pipeline on the SAME dataset. LLM disabled for clustering-only timing.
    cfg = PipelineConfig(
        **base, refine_incidents_enabled=True,
        refine_gap_seconds=selected["gap_seconds"],
        refine_max_span_seconds=selected["max_span_seconds"],
        refine_max_distance=selected["max_distance"],
        enable_llm=False, llm_provider="mock", output_dir=str(out)
    )
    pipeline = AlertPipeline(cfg)
    report = pipeline.run_full_comparison(df)
    report["proposed_system"]["system_name"] = "Proposed (Embedding + HDBSCAN + refinement; LLM disabled)"
    report["proposed_system"]["refinement_config"] = selected
    pipeline.export_results(report, output_dir=out)
    summary_path = out / "comparison_summary.md"
    summary_path.write_text(summary_path.read_text(encoding="utf-8").replace(
        "Proposed (Embedding + LLM)", "Proposed (Embedding + HDBSCAN + Refinement; no LLM)"
    ), encoding="utf-8")
    plot_comparison_chart(report, out)
    comparison = []
    for method, key in [("Baseline 1", "baseline_rulebased"),
                        ("Baseline 2", "baseline_tfidf"), ("Proposed refined", "proposed_system")]:
        predicted = np.asarray(report[key]["predicted_labels"])
        comparison.append(dict(method=method, **quality(truth, expected, predicted),
                               seconds=report[key]["execution_time_seconds"]))
        if key == "proposed_system":
            save_mapping(df, predicted, out)
            # Labels may be renumbered; compare partition rather than integer IDs.
            if not np.isclose(adjusted_rand_score(refined, predicted), 1):
                print("WARNING: Calibration partition differs from actual pipeline result. Use actual pipeline metrics.")
    pd.DataFrame(comparison).to_csv(out / "robust_comparison.csv", index=False)
    print("\nSelected configuration:", json.dumps(selected, indent=2))
    print(pd.DataFrame(comparison).to_string(index=False))
    print("Calibration data is not an independent test." if args.calibrate else "Fixed configuration evaluation complete.")
    print("Saved:", out)


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.ERROR)
    main()
