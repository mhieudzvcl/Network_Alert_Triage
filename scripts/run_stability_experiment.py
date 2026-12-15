# -*- coding: utf-8 -*-
"""
Multi-Run Stability & Ablation Experiment Runner
================================================

Chạy thực nghiệm lặp lại N lần với các seed khác nhau để kiểm chứng tính ổn định
(Mean ± Std) và chạy Ablation Study (so sánh các biến thể: Rule-Based, TF-IDF,
Pure Semantic alpha=1.0, Hybrid Proposed alpha=0.40) theo đúng yêu cầu đánh giá
định lượng khoa học cho Báo cáo Checkpoint & Cuối kỳ.

Usage:
    python scripts/run_stability_experiment.py --runs 5 --llm-provider mock
    python scripts/run_stability_experiment.py --runs 5 --llm-provider gemini
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data_generator.alert_generator import AlertGenerator
from src.pipeline import AlertPipeline, PipelineConfig

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")


def summarize_runs(records: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Tính Mean và Std cho từng chỉ số qua N lần chạy."""
    if not records:
        return {}
    keys = records[0].keys()
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in records]
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return summary


def run_multi_trial(
    n_runs: int = 5,
    llm_provider: str = "mock",
    llm_model: str = "gemini-3.8-flash",
    alpha: float = 0.40,
    output_dir: Path = Path("results"),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    systems: Dict[str, List[Dict[str, float]]] = {
        "Baseline 1: Rule-Based": [],
        "Baseline 2: TF-IDF + DBSCAN": [],
        "Ablation: Pure Semantic (alpha=1.0)": [],
        f"Proposed: Hybrid (alpha={alpha:.2f}) + LLM": [],
    }

    print("=" * 78)
    print(f"  CHẠY THỰC NGHIỆM ĐỘ ỔN ĐỊNH ({n_runs} LẦN LẶP ĐỘC LẬP) - ĐỀ TÀI B3")
    print("=" * 78)
    print(f"• LLM Provider: {llm_provider} ({llm_model}) | Alpha: {alpha}")

    # Khởi tạo pipeline 1 lần để tái sử dụng model embedding (nhanh hơn nhiều)
    cfg_proposed = PipelineConfig(alpha=alpha, llm_provider=llm_provider, llm_model=llm_model, enable_llm=True)
    pipe_proposed = AlertPipeline(cfg_proposed)

    cfg_semantic = PipelineConfig(alpha=1.0, llm_provider="mock", enable_llm=False)
    pipe_semantic = AlertPipeline(cfg_semantic)
    # Chia sẻ model embedding đã load
    pipe_semantic.preprocessor = pipe_proposed.preprocessor

    for run_idx in range(n_runs):
        seed = 42 + run_idx * 10
        gen = AlertGenerator(seed=seed, noise_ratio=0.15)
        df = gen.generate_full_benchmark()
        print(f"\n[Run {run_idx + 1}/{n_runs}] Seed={seed}, Tổng số alerts={len(df)}")

        # 1. Proposed System (Hybrid + LLM)
        res_prop = pipe_proposed.run_proposed_system(df)
        m_prop = res_prop["clustering_metrics"]
        systems[f"Proposed: Hybrid (alpha={alpha:.2f}) + LLM"].append({
            "alert_reduction_rate": m_prop["alert_reduction_rate"],
            "incident_recall": m_prop["incident_recall"],
            "incident_precision": m_prop["incident_precision"],
            "clustering_purity": m_prop["clustering_purity"],
            "adjusted_rand_index": m_prop["adjusted_rand_index"],
            "normalized_mutual_info": m_prop["normalized_mutual_info"],
            "execution_time_seconds": res_prop["execution_time_seconds"],
        })

        # 2. Baseline 1: Rule-Based
        res_rule = pipe_proposed.run_baseline_rulebased(df)
        m_rule = res_rule["clustering_metrics"]
        systems["Baseline 1: Rule-Based"].append({
            "alert_reduction_rate": m_rule["alert_reduction_rate"],
            "incident_recall": m_rule["incident_recall"],
            "incident_precision": m_rule["incident_precision"],
            "clustering_purity": m_rule["clustering_purity"],
            "adjusted_rand_index": m_rule["adjusted_rand_index"],
            "normalized_mutual_info": m_rule["normalized_mutual_info"],
            "execution_time_seconds": res_rule["execution_time_seconds"],
        })

        # 3. Baseline 2: TF-IDF
        res_tfidf = pipe_proposed.run_baseline_tfidf(df)
        m_tfidf = res_tfidf["clustering_metrics"]
        systems["Baseline 2: TF-IDF + DBSCAN"].append({
            "alert_reduction_rate": m_tfidf["alert_reduction_rate"],
            "incident_recall": m_tfidf["incident_recall"],
            "incident_precision": m_tfidf["incident_precision"],
            "clustering_purity": m_tfidf["clustering_purity"],
            "adjusted_rand_index": m_tfidf["adjusted_rand_index"],
            "normalized_mutual_info": m_tfidf["normalized_mutual_info"],
            "execution_time_seconds": res_tfidf["execution_time_seconds"],
        })

        # 4. Ablation: Pure Semantic (alpha=1.0, không dùng thời gian)
        res_sem = pipe_semantic.run_proposed_system(df)
        m_sem = res_sem["clustering_metrics"]
        systems["Ablation: Pure Semantic (alpha=1.0)"].append({
            "alert_reduction_rate": m_sem["alert_reduction_rate"],
            "incident_recall": m_sem["incident_recall"],
            "incident_precision": m_sem["incident_precision"],
            "clustering_purity": m_sem["clustering_purity"],
            "adjusted_rand_index": m_sem["adjusted_rand_index"],
            "normalized_mutual_info": m_sem["normalized_mutual_info"],
            "execution_time_seconds": res_sem["execution_time_seconds"],
        })

    # Tổng hợp Mean ± Std
    aggregated: Dict[str, Any] = {sys_name: summarize_runs(recs) for sys_name, recs in systems.items()}

    json_out = output_dir / "stability_report.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"n_runs": n_runs, "alpha": alpha, "results": aggregated}, f, indent=2, ensure_ascii=False)

    # Xuất bảng Markdown Mean ± Std
    md_lines = [
        f"# KẾT QUẢ THỰC NGHIỆM ĐỘ ỔN ĐỊNH ({n_runs} LẦN CHẠY ĐỘC LẬP)\n",
        "| Hệ thống / Phương pháp | Reduction Rate (%) | Incident Recall | Incident Precision | Purity | ARI | NMI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    print("\n" + "=" * 100)
    print(f"  TỔNG HỢP MEAN ± STD QUA {n_runs} LẦN CHẠY ĐỘC LẬP")
    print("=" * 100)
    print(f"{'Hệ thống':<40} | {'Reduction (%)':<14} | {'Recall':<13} | {'ARI':<13} | {'NMI':<13}")
    print("-" * 100)

    for sys_name, stats in aggregated.items():
        red = f"{stats['alert_reduction_rate']['mean']:.2f} ± {stats['alert_reduction_rate']['std']:.2f}"
        rec = f"{stats['incident_recall']['mean']:.3f} ± {stats['incident_recall']['std']:.3f}"
        pre = f"{stats['incident_precision']['mean']:.3f} ± {stats['incident_precision']['std']:.3f}"
        pur = f"{stats['clustering_purity']['mean']:.3f} ± {stats['clustering_purity']['std']:.3f}"
        ari = f"{stats['adjusted_rand_index']['mean']:.3f} ± {stats['adjusted_rand_index']['std']:.3f}"
        nmi = f"{stats['normalized_mutual_info']['mean']:.3f} ± {stats['normalized_mutual_info']['std']:.3f}"

        print(f"{sys_name:<40} | {red:<14} | {rec:<13} | {ari:<13} | {nmi:<13}")
        md_lines.append(f"| **{sys_name}** | {red} | {rec} | {pre} | {pur} | {ari} | {nmi} |")

    md_out = output_dir / "stability_summary.md"
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("=" * 100)
    print(f"[DONE] Đã lưu báo cáo ổn định tại: {md_out} và {json_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-run stability & ablation experiment")
    parser.add_argument("--runs", type=int, default=5, help="Số lần chạy lặp lại (mặc định: 5)")
    parser.add_argument("--llm-provider", type=str, default="mock", choices=["mock", "gemini", "openai", "ollama"])
    parser.add_argument("--llm-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--alpha", type=float, default=0.40)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    run_multi_trial(
        n_runs=args.runs,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        alpha=args.alpha,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
