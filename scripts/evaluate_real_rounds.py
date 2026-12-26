# -*- coding: utf-8 -*-
"""
Đánh giá lặp trên NHIỀU VÒNG cảnh báo thật (results/real_runs/round_XX/).

Mỗi vòng được gom cụm độc lập (tau tự thích nghi theo độ dài vòng), so sánh 3 hệ thống
(Rule-Based, TF-IDF+DBSCAN, Proposed) rồi báo cáo Mean ± Std. Nếu dùng LLM thật
(--llm-provider groq|gemini) còn tính thêm Root-Cause Hit Rate: LLM có nêu đúng thiết bị
gốc (theo Ground Truth gieo lỗi) trong trường `root_cause` hay không.

Cách dùng:
    python scripts/evaluate_real_rounds.py                       # chỉ phân cụm (LLM mock)
    python scripts/evaluate_real_rounds.py --llm-provider groq   # thêm RCA hit-rate bằng LLM thật
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.run_experiment import load_real_alerts_with_gt  # noqa: E402
from src.pipeline import AlertPipeline, PipelineConfig  # noqa: E402

logging.basicConfig(level=logging.WARNING)

METRICS = [
    ("alert_reduction_rate", "Reduction (%)", "{:.2f}"),
    ("incident_recall", "Recall", "{:.3f}"),
    ("incident_precision", "Precision", "{:.3f}"),
    ("clustering_purity", "Purity", "{:.3f}"),
    ("adjusted_rand_index", "ARI", "{:.3f}"),
    ("normalized_mutual_info", "NMI", "{:.3f}"),
]
SYSTEMS = [
    ("baseline_rulebased", "Baseline 1: Rule-Based"),
    ("baseline_tfidf", "Baseline 2: TF-IDF + DBSCAN"),
    ("proposed_system", "Proposed: Hybrid + LLM"),
]
IP_OF = {
    "web-nginx": "172.28.1.10",
    "app-api": "172.28.1.11",
    "postgres-db": "172.28.1.12",
    "redis-cache": "172.28.1.13",
    "net-gateway": "172.28.1.14",
    "coredns": "172.28.1.15",
}


def rca_hits(report: Dict[str, Any], df: pd.DataFrame, gt_events: List[Dict[str, Any]]) -> List[bool]:
    """Với mỗi cụm Proposed: lấy sự cố thật chiếm đa số -> thiết bị gốc -> kiểm tra LLM có nêu đúng."""
    root_of = {e["incident_id"]: e["root_device"] for e in gt_events}
    prop = report["proposed_system"]
    hits: List[bool] = []
    by_cluster = {f"cluster_{cid}": idxs for cid, idxs in prop["clusters_map"].items() if cid != "-1"}
    for inc in prop.get("incidents", []):
        idxs = by_cluster.get(inc.get("cluster_id"), [])
        if not idxs:
            continue
        majority, _ = Counter(df.iloc[idxs]["ground_truth_incident_id"].tolist()).most_common(1)[0]
        root = root_of.get(majority)
        if root is None:  # cụm chủ yếu là nhiễu: không tính
            continue
        text = str(inc.get("root_cause", "")).lower()
        norm_text = text.replace("-", "").replace("\u2011", "").replace(" ", "")
        norm_root = root.lower().replace("-", "")
        hits.append(root.lower() in text or norm_root in norm_text or IP_OF.get(root, "@@") in text)
    return hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("results/real_runs"))
    parser.add_argument("--llm-provider", default="mock", choices=["mock", "groq", "gemini", "openai", "ollama"])
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--alpha", type=float, default=0.40)
    args = parser.parse_args()

    rounds = sorted(p for p in args.runs_dir.glob("round_*") if (p / "alerts.json").exists())
    if not rounds:
        raise SystemExit(f"Không có vòng nào trong {args.runs_dir}. Chạy scripts/run_real_rounds.py trước.")

    per_round: List[Dict[str, Any]] = []
    all_hits: List[bool] = []
    for rd in rounds:
        df = load_real_alerts_with_gt(rd / "alerts.json", rd / "ground_truth.json")
        gt_events = json.loads((rd / "ground_truth.json").read_text(encoding="utf-8"))
        cfg_kwargs: Dict[str, Any] = dict(alpha=args.alpha, llm_provider=args.llm_provider)
        if args.llm_model:
            cfg_kwargs["llm_model"] = args.llm_model
        elif args.llm_provider == "groq":
            cfg_kwargs["llm_model"] = "openai/gpt-oss-120b"
        pipe = AlertPipeline(PipelineConfig(**cfg_kwargs))
        rep = pipe.run_full_comparison(df)
        n_inc = len({g for g in df["ground_truth_incident_id"] if g != "noise"})
        row: Dict[str, Any] = {"round": rd.name, "n_alerts": len(df), "n_incidents": n_inc, "tau": rep["proposed_system"].get("tau_seconds_used")}
        for key, _ in SYSTEMS:
            row[key] = rep[key].get("clustering_metrics") or {}
        row["n_clusters_proposed"] = rep["proposed_system"]["n_clusters"]
        if args.llm_provider != "mock":
            hits = rca_hits(rep, df, gt_events)
            row["rca_hits"] = hits
            all_hits.extend(hits)
        (rd / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        per_round.append(row)
        print(f"[{rd.name}] alerts={row['n_alerts']} incidents={n_inc} clusters={row['n_clusters_proposed']} tau={row['tau']}s "
              f"ARI(prop)={row['proposed_system'].get('adjusted_rand_index', 0):.3f}")

    lines = [
        "# KẾT QUẢ ĐÁNH GIÁ LẶP TRÊN CẢNH BÁO THẬT (DOCKER LAB)",
        "",
        f"Số vòng độc lập: **{len(per_round)}** · Tổng cảnh báo thật: **{sum(r['n_alerts'] for r in per_round)}** · "
        f"Tổng sự cố gieo thật: **{sum(r['n_incidents'] for r in per_round)}** · LLM: `{args.llm_provider}`",
        "",
        "| Hệ thống | " + " | ".join(m[1] for m in METRICS) + " |",
        "| :--- | " + " | ".join(":---:" for _ in METRICS) + " |",
    ]
    summary: Dict[str, Any] = {"rounds": [r["round"] for r in per_round], "systems": {}}
    for key, label in SYSTEMS:
        cells = []
        summary["systems"][key] = {}
        for mk, _, fmt in METRICS:
            vals = np.array([r[key].get(mk, 0.0) for r in per_round], dtype=float)
            mean, std = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            summary["systems"][key][mk] = {"mean": mean, "std": std, "values": vals.tolist()}
            cells.append(f"{fmt.format(mean)} ± {fmt.format(std)}")
        lines.append(f"| **{label}** | " + " | ".join(cells) + " |")
    if all_hits:
        rate = sum(all_hits) / len(all_hits)
        summary["rca_hit_rate"] = {"hits": int(sum(all_hits)), "total": len(all_hits), "rate": rate}
        lines += ["", f"**Root-Cause Hit Rate (LLM nêu đúng thiết bị gốc):** {sum(all_hits)}/{len(all_hits)} cụm = **{rate * 100:.1f}%**"]
    lines += ["", "| Vòng | Cảnh báo | Sự cố thật | Cụm (Proposed) | τ (s) | ARI Rule | ARI TF-IDF | ARI Proposed |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for r in per_round:
        lines.append(
            f"| {r['round']} | {r['n_alerts']} | {r['n_incidents']} | {r['n_clusters_proposed']} | {r['tau']} | "
            f"{r['baseline_rulebased'].get('adjusted_rand_index', 0):.3f} | {r['baseline_tfidf'].get('adjusted_rand_index', 0):.3f} | "
            f"{r['proposed_system'].get('adjusted_rand_index', 0):.3f} |"
        )
    out_md = args.runs_dir.parent / "real_runs_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.runs_dir.parent / "real_runs_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\n[OK] Đã lưu {out_md}")


if __name__ == "__main__":
    main()
