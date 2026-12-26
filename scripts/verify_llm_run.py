"""Verify a real LLM run against the fixed clustering benchmark and export review rows."""
import argparse
import csv
import json
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("llm_dir", type=Path)
    parser.add_argument("--provider", default="groq")
    args = parser.parse_args()
    raw = read(args.run_dir / "live_alerts.json")
    alerts = raw["alerts"] if isinstance(raw, dict) else raw
    events = read(args.run_dir / "live_ground_truth.json")
    root_by_gt = {str(x["incident_id"]): x.get("root_device", "") for x in events}
    ref = read(args.run_dir / "refinement_verification/full_experiment_report.json")["proposed_system"]
    report = read(args.llm_dir / "full_experiment_report.json")
    new = report["proposed_system"]
    a, b = ref["predicted_labels"], new["predicted_labels"]
    same_data = report.get("input_file_sha256") == hashlib.sha256(
        (args.run_dir / "live_alerts.json").read_bytes()).hexdigest()
    same_partition = len(a) == len(b) == len(alerts) and np.isclose(adjusted_rand_score(a,b), 1.0)
    old_cfg = ref.get("refinement_config")
    cfg = new.get("clustering_config", {})
    same_config = bool(old_cfg) and all(cfg.get(k) == v for k,v in old_cfg.items())
    same_config = same_config and cfg.get("refine_incidents_enabled") is True
    timings = {x["cluster_id"]: x for x in new.get("llm_incident_timings", [])}
    rows = []
    expected_clusters = {f"cluster_{k}" for k in new["clusters_map"] if int(k) >= 0}
    seen = []
    for inc in new.get("incidents", []):
        cid = str(inc.get("cluster_id"))
        seen.append(cid)
        indices = new["clusters_map"].get(cid.removeprefix("cluster_"), [])
        gt = sorted({str(alerts[i].get("ground_truth_incident_id", "")) for i in indices})
        roots = sorted({root_by_gt.get(k, "") for k in gt} - {""})
        tokens = inc.get("token_usage") or {}
        reasoning = inc.get("raw_reasoning") or {}
        regex = isinstance(reasoning, dict) and reasoning.get("parse_method") == "regex_fallback"
        real = (str(inc.get("llm_provider", "")).lower() == args.provider.lower()
                and int(tokens.get("total_tokens") or 0) > 0)
        usable = (real and not regex and str(inc.get("priority")) in {"P1","P2","P3","P4"}
                  and bool(str(inc.get("root_cause") or "").strip())
                  and bool(str(inc.get("incident_summary") or "").strip())
                  and bool(inc.get("remediation_steps")))
        rows.append({
            "cluster": cid, "alerts": len(indices), "ground_truth_incidents": "; ".join(gt),
            "expected_root_device": "; ".join(roots), "llm_provider": inc.get("llm_provider"),
            "llm_model": inc.get("llm_model"), "root_cause": inc.get("root_cause"),
            "priority": inc.get("priority"), "summary": inc.get("incident_summary"),
            "remediation": json.dumps(inc.get("remediation_steps", []), ensure_ascii=False),
            "real_llm": real, "structured_output_check": usable,
            "total_tokens": tokens.get("total_tokens", 0),
            "estimated_cost_usd": tokens.get("estimated_cost_usd"),
            "latency_seconds": timings.get(cid, {}).get("latency_seconds"),
        })
    if rows:
        with (args.llm_dir / "llm_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    all_clusters = set(seen) == expected_clusters and len(seen) == len(expected_clusters)
    batch = new.get("llm_batch") or {}
    usage = new.get("llm_usage") or {}
    stats = {
        "same_input_bytes": bool(same_data), "same_partition_as_verified": bool(same_partition),
        "same_frozen_configuration": bool(same_config),
        "expected_clusters": len(expected_clusters), "analyzed_clusters": len(rows),
        "real_llm_clusters": sum(r["real_llm"] for r in rows),
        "structured_output_clusters": sum(r["structured_output_check"] for r in rows),
        "batch_triage_real": bool(batch.get("total_tokens", 0) > 0),
        "total_usage": usage,
        "mean_incident_latency_seconds": round(float(np.mean([r["latency_seconds"] for r in rows
            if r["latency_seconds"] is not None])), 3) if any(r["latency_seconds"] is not None for r in rows) else None,
        "pipeline_seconds": new.get("execution_time_seconds"),
    }
    stats["llm_smoke_pass"] = bool(same_data and same_partition and same_config and all_clusters
        and len(rows) > 0 and all(r["structured_output_check"] for r in rows)
        and stats["batch_triage_real"] and str(usage.get("provider","")).lower() == args.provider.lower())
    (args.llm_dir / "llm_validation.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("Manual root cause / priority / summary review:", args.llm_dir / "llm_review.csv")
    print("LLM smoke test checks execution and fields, not semantic correctness.")
    if not stats["llm_smoke_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
