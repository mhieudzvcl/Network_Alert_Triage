#!/usr/bin/env python3
"""10-run real-LLM evaluation with frozen inputs and adjudicated Root Cause scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MODEL = "openai/gpt-oss-120b"
PROVIDER = "groq"
N_RUNS = 10
PRIORITIES = {"P1", "P2", "P3", "P4"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup(run):
    raw = read_json(run / "live_alerts.json")
    alerts = raw["alerts"] if isinstance(raw, dict) else raw
    events = read_json(run / "live_ground_truth.json")
    by_id = {str(e["incident_id"]): e for e in events}
    ref = read_json(run / "refinement_verification/full_experiment_report.json")["proposed_system"]
    cfg = ref.get("refinement_config")
    if not cfg or read_json(Path("config/optimized_clustering.json")) != cfg:
        raise ValueError("Current optimized clustering config differs from the verified benchmark.")
    if len(alerts) != 100 or len(by_id) != 11:
        raise ValueError("This protocol expects the verified 100-alert / 11-incident dataset.")
    ref_clusters = {}
    seen = []
    for cid, members in ref["clusters_map"].items():
        if int(cid) < 0:
            raise ValueError("Expected no noise in this benchmark.")
        gt = {str(alerts[i]["ground_truth_incident_id"]) for i in members}
        if len(gt) != 1 or next(iter(gt)) not in by_id:
            raise ValueError(f"Reference cluster {cid} is not pure.")
        ref_clusters[str(cid)] = {"members": sorted(members), "incident_id": next(iter(gt))}
        seen.extend(members)
    if len(ref_clusters) != 12 or sorted(seen) != list(range(len(alerts))):
        raise ValueError("Reference partition must cover all 100 alerts in 12 clusters.")
    return alerts, by_id, cfg, ref_clusters


def prepare(run, out):
    alerts, events, _, _ = setup(run)
    p = out / "priority_reference.csv"
    if p.exists():
        raise SystemExit(f"Reference already exists: {p}. Not overwriting.")
    rows = []
    for gt, event in events.items():
        items = [a for a in alerts if str(a["ground_truth_incident_id"]) == gt]
        rows.append({
            "incident_id": gt,
            "scenario": event.get("scenario", ""),
            "expected_root_device": event.get("root_device", ""),
            "expected_fault": event.get("title", event.get("scenario", "")),
            "alerts": len(items),
            "alert_names_observed": "; ".join(sorted({str(a.get("alert_name", "")) for a in items})),
            "affected_instances_observed": "; ".join(sorted({str(a.get("instance", "")) for a in items})),
            "severity_counts": json.dumps(Counter(str(a.get("severity", "")) for a in items), ensure_ascii=False),
            "priority_gt": "",
            "priority_justification": "",
        })
    write_csv(p, rows)
    print("Created:", p)
    print("Assign a P1–P4 priority and justification for ALL 11 incidents independently of LLM outputs.")


def freeze(run, out):
    _, events, cfg, ref_clusters = setup(run)
    refpath = out / "priority_reference.csv"
    proto_path = out / "protocol.json"
    if proto_path.exists():
        raise SystemExit("Protocol already frozen. Use a new evaluation directory for any changed references.")
    labels = read_csv(refpath)
    if len(labels) != len(events) or {r["incident_id"] for r in labels} != set(events):
        raise ValueError("Priority reference must contain exactly one row per expected incident.")
    for row in labels:
        event = events[row["incident_id"]]
        if row["expected_root_device"] != str(event.get("root_device", "")):
            raise ValueError(f"Ground truth root device changed: {row['incident_id']}")
        if row["expected_fault"] != str(event.get("title", event.get("scenario", ""))):
            raise ValueError(f"Ground truth fault changed: {row['incident_id']}")
        if row["priority_gt"].strip().upper() not in PRIORITIES or not row["priority_justification"].strip():
            raise ValueError(f"Set priority_gt (P1–P4) and priority_justification for {row['incident_id']}")
    proto = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "provider": PROVIDER, "model": MODEL, "planned_runs": N_RUNS,
        "alerts_sha256": digest(run / "live_alerts.json"),
        "ground_truth_sha256": digest(run / "live_ground_truth.json"),
        "priority_reference_sha256": digest(refpath),
        "optimized_config_sha256": digest(Path("config/optimized_clustering.json")),
        "clustering_configuration": cfg,
        "reference_clusters": ref_clusters,
        "root_scoring": "Human checks probable fault and root device against injected incident. Exact device mention alone is insufficient.",
        "priority_scoring": "Exact P1-P4 match against independently frozen reference.",
        "primary_denominator": "12 fixed reference clusters per attempted run; technical failures count incorrect.",
        "secondary_denominator": "11 true incidents per attempted run; all fragments must be correct.",
    }
    write_json(proto_path, proto)
    print("Frozen evaluation protocol:", proto_path)


def check_frozen(run, out):
    proto = read_json(out / "protocol.json")
    for name, path in [
        ("alerts_sha256", run / "live_alerts.json"),
        ("ground_truth_sha256", run / "live_ground_truth.json"),
        ("priority_reference_sha256", out / "priority_reference.csv"),
        ("optimized_config_sha256", Path("config/optimized_clustering.json")),
    ]:
        if digest(path) != proto[name]:
            raise ValueError(f"Frozen file changed: {path}. Do not mix protocols.")
    if proto["model"] != MODEL or proto["provider"] != PROVIDER or proto["planned_runs"] != N_RUNS:
        raise ValueError("Frozen protocol uses a different model or run count.")
    return proto


def run_logged(cmd, log):
    with log.open("w", encoding="utf-8") as f:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise


def execute(run, out, start, end, pause):
    check_frozen(run, out)
    if not 1 <= start <= end <= N_RUNS:
        raise ValueError("Valid run range: 1–10.")
    for i in range(start, end + 1):
        folder = out / f"run_{i:02d}"
        if folder.exists():
            print(f"{folder.name} exists; preserving it and skipping.")
            continue
        folder.mkdir()
        status = {"run": i, "started_utc": datetime.now(timezone.utc).isoformat(),
                  "pipeline_exit": None, "verify_exit": None, "completed": False}
        status_path = folder / "status.json"
        write_json(status_path, status)
        t0 = time.monotonic()
        print(f"=== RUN {i}/10 ===", flush=True)
        try:
            rc = run_logged([sys.executable, "-u", "scripts/run_experiment.py",
                             "--input-file", str(run / "live_alerts.json"),
                             "--ground-truth-file", str(run / "live_ground_truth.json"),
                             "--llm-provider", PROVIDER, "--llm-model", MODEL,
                             "--output-dir", str(folder)], folder / "pipeline.log")
            status["pipeline_exit"] = rc
            if rc == 0:
                status["verify_exit"] = run_logged(
                    [sys.executable, "scripts/verify_llm_run.py", str(run), str(folder),
                     "--provider", PROVIDER], folder / "verification.log")
            status["completed"] = True
        finally:
            status["wall_seconds"] = round(time.monotonic() - t0, 3)
            status["ended_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(status_path, status)
        log = (folder / "pipeline.log").read_text(encoding="utf-8", errors="replace").lower()
        if status["pipeline_exit"] != 0 or "http 429" in log or "too many requests" in log:
            print("Stopping after this recorded attempt. Inspect quota/logs; resume unstarted runs later.")
            break
        if i < end:
            time.sleep(pause)


def assess_rows(run, out):
    proto = check_frozen(run, out)
    alerts, events, _, _ = setup(run)
    labels = {r["incident_id"]: r for r in read_csv(out / "priority_reference.csv")}
    rows = []
    for idx in range(1, N_RUNS + 1):
        folder = out / f"run_{idx:02d}"
        if not (folder / "status.json").exists():
            continue
        status = read_json(folder / "status.json")
        reportpath = folder / "full_experiment_report.json"
        report = read_json(reportpath) if reportpath.exists() else {}
        proposed = report.get("proposed_system", {})
        cfg = proposed.get("clustering_config", {})
        cfg_ok = (cfg.get("refine_incidents_enabled") is True and
                  all(cfg.get(k) == v for k, v in proto["clustering_configuration"].items()))
        input_ok = report.get("input_file_sha256") == proto["alerts_sha256"]
        partition_ok = ({tuple(sorted(v)) for k, v in proposed.get("clusters_map", {}).items()
                         if int(k) >= 0} ==
                        {tuple(v["members"]) for v in proto["reference_clusters"].values()})
        actual = {tuple(sorted(v)): f"cluster_{k}" for k,v in proposed.get("clusters_map", {}).items()
                  if int(k) >= 0}
        analyses = {str(v.get("cluster_id")): v for v in proposed.get("incidents", [])}
        for cid, ref in sorted(proto["reference_clusters"].items(), key=lambda t: int(t[0])):
            gt = ref["incident_id"]
            lc = actual.get(tuple(ref["members"]), "")
            pred = analyses.get(lc, {})
            tok = pred.get("token_usage") or {}
            reasoning = pred.get("raw_reasoning") or {}
            regex_bad = isinstance(reasoning, dict) and reasoning.get("parse_method") == "regex_fallback"
            provider_ok = pred.get("llm_provider") == PROVIDER and pred.get("llm_model") == MODEL
            technical_ok = bool(cfg_ok and input_ok and partition_ok and provider_ok and
                                (tok.get("total_tokens") or 0) > 0 and not regex_bad and
                                str(pred.get("root_cause") or "").strip() and
                                str(pred.get("incident_summary") or "").strip() and
                                pred.get("remediation_steps") and pred.get("priority") in PRIORITIES)
            expected = labels[gt]["priority_gt"].strip().upper()
            priority_ok = int(technical_ok and pred.get("priority") == expected)
            rows.append({
                "run": f"{idx:02d}", "ref_cluster": f"cluster_{cid}", "actual_cluster": lc,
                "incident_id": gt, "expected_root_device": labels[gt]["expected_root_device"],
                "expected_fault": labels[gt]["expected_fault"],
                "priority_gt": expected, "predicted_priority": pred.get("priority", ""),
                "predicted_root_cause": pred.get("root_cause", ""),
                "technical_valid": int(technical_ok), "priority_correct": priority_ok,
                "tokens": tok.get("total_tokens", 0),
                "root_correct": "" if technical_ok else 0,
                "root_review_note": "" if technical_ok else "Technical failure / missing output; scored 0",
            })
    return rows


def review(run, out):
    rows = assess_rows(run, out)
    started = len({r["run"] for r in rows})
    if started != N_RUNS:
        raise SystemExit(f"Only {started}/10 attempts recorded. Finish the planned attempts before creating final review.")
    ref = out / "root_review.csv"
    if ref.exists():
        raise SystemExit("Review CSV already exists; preserving human annotations.")
    write_csv(ref, rows)
    print(f"Created {len(rows)} review rows across {started} attempts:", ref)
    print("For valid rows, fill root_correct with 1 = correct device AND probable fault, 0 = incorrect.")
    print("Technical failures are scored as 0; priority_correct is computed from frozen labels.")


def score(run, out):
    regenerated = assess_rows(run, out)
    if len({r["run"] for r in regenerated}) != N_RUNS:
        raise SystemExit("Score only after all ten attempts have been recorded.")
    human_rows = read_csv(out / "root_review.csv")
    keys = lambda r: (str(r["run"]).zfill(2), r["ref_cluster"])
    annotations = {keys(r): r for r in human_rows}
    if len(annotations) != len(regenerated) or len(annotations) != len(human_rows):
        raise ValueError("Review rows must match all 120 expected cluster predictions.")
    for row in regenerated:
        key = keys(row)
        h = annotations.get(key)
        if h is None:
            raise ValueError(f"Missing review row {key}")
        for field in ("incident_id", "expected_root_device", "expected_fault",
                      "predicted_root_cause", "predicted_priority", "priority_gt"):
            if str(row[field]) != h[field]:
                raise ValueError(f"Review source changed at {key}: {field}")
        if not row["technical_valid"]:
            row["root_correct"] = 0
        else:
            value = h["root_correct"].strip()
            if value not in ("0", "1"):
                raise ValueError(f"Human root_correct must be 0 or 1 at {key}")
            row["root_correct"] = int(value)
        row["root_review_note"] = h.get("root_review_note", "")
    # Cluster-level and stricter incident-level (all fragments correct).
    per_run = []
    for runid in sorted({r["run"] for r in regenerated}):
        g = [r for r in regenerated if r["run"] == runid]
        if len(g) != 12:
            raise ValueError(f"Expected 12 predictions, got {len(g)}")
        incident_ids = sorted({r["incident_id"] for r in g})
        root_inc = [all(r["root_correct"] for r in g if r["incident_id"] == gt) for gt in incident_ids]
        prio_inc = [all(r["priority_correct"] for r in g if r["incident_id"] == gt) for gt in incident_ids]
        per_run.append({
            "run": runid,
            "root_correct_clusters": sum(r["root_correct"] for r in g),
            "priority_correct_clusters": sum(r["priority_correct"] for r in g),
            "root_cause_accuracy": sum(r["root_correct"] for r in g)/len(g),
            "priority_accuracy": sum(r["priority_correct"] for r in g)/len(g),
            "incident_root_cause_accuracy": sum(root_inc)/len(root_inc),
            "incident_priority_accuracy": sum(prio_inc)/len(prio_inc),
            "technical_success_rate": sum(r["technical_valid"] for r in g)/len(g),
            "expected_clusters": len(g),
            "expected_incidents": len(incident_ids),
        })
    summary = []
    for metric in ("root_cause_accuracy", "priority_accuracy",
                   "incident_root_cause_accuracy", "incident_priority_accuracy", "technical_success_rate"):
        values = [r[metric] for r in per_run]
        summary.append({"metric": metric, "runs": len(values),
                        "mean": round(statistics.mean(values), 6),
                        "std": round(statistics.stdev(values), 6),
                        "mean_percent": round(statistics.mean(values)*100, 4),
                        "std_percentage_points": round(statistics.stdev(values)*100, 4)})
    write_csv(out / "accuracy_per_run.csv", per_run)
    write_csv(out / "accuracy_summary.csv", summary)
    write_csv(out / "scored_predictions.csv", regenerated)
    for s in summary:
        print(f"{s['metric']}: {s['mean_percent']:.4f}% +/- {s['std_percentage_points']:.4f} pp (n={s['runs']})")
    print("Saved:", out / "accuracy_summary.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    sp = p.add_subparsers(dest="command", required=True)
    sp.add_parser("prepare")
    sp.add_parser("freeze")
    s = sp.add_parser("run")
    s.add_argument("--start", type=int, required=True)
    s.add_argument("--end", type=int, required=True)
    s.add_argument("--pause", type=int, default=60)
    sp.add_parser("review")
    sp.add_parser("score")
    args = p.parse_args()
    run = args.run_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        if args.pause < 0:
            raise ValueError("pause must be nonnegative")
        execute(run, out, args.start, args.end, args.pause)
    else:
        {"prepare": prepare, "freeze": freeze, "review": review, "score": score}[args.command](run, out)


if __name__ == "__main__":
    main()
