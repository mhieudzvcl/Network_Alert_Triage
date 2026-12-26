# -*- coding: utf-8 -*-
"""
Experiment Runner - Kịch bản chạy thực nghiệm và xuất báo cáo so sánh
=====================================================================

CLI runner tự động hóa quá trình kiểm thử, chạy song song 3 phương pháp
(Baseline Rule-based, Baseline TF-IDF, Proposed Embedding+LLM),
tính toán các chỉ số và xuất bảng kết quả Markdown & biểu đồ.

Usage:
    python scripts/run_experiment.py --scenario ALL --llm-provider mock
    python scripts/run_experiment.py --scenario core_router_link_down --alpha 0.65
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Thêm đường dẫn project root vào sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data_generator.alert_generator import AlertGenerator
from src.data_generator.fault_scenarios import get_all_scenario_names
from src.pipeline import AlertPipeline, PipelineConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ExperimentRunner")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AIOps Alert Clustering & Prioritization Experiment Runner"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="ALL",
        help="Tên kịch bản hoặc 'ALL' để chạy toàn bộ benchmark (mặc định: ALL)",
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="mock",
        choices=["mock", "gemini", "groq", "openai", "ollama"],
        help="Backend LLM sử dụng (mặc định: mock)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="gemini-3.8-flash",
        help="Tên model LLM",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Trọng số ngữ nghĩa (mặc định: cấu hình tối ưu đã xác nhận)",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Hằng số suy giảm thời gian tau (giây); bỏ trống để dùng cấu hình tối ưu",
    )
    parser.add_argument(
        "--noise-ratio",
        type=float,
        default=0.15,
        help="Tỷ lệ chèn cảnh báo nhiễu (mặc định: 0.15)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Thư mục xuất báo cáo (mặc định: results)",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Đọc cảnh báo thật từ file JSON/CSV (ví dụ: results/live_alerts.json) thay vì bộ sinh dữ liệu",
    )
    parser.add_argument(
        "--ground-truth-file",
        type=str,
        default="results/live_ground_truth.json",
        help="File ghi nhận mốc gieo sự cố thật (mặc định: results/live_ground_truth.json)",
    )
    parser.add_argument("--no-llm", action="store_true", help="Evaluate clustering without calling any LLM")
    return parser.parse_args()


def load_real_alerts_with_gt(input_path: Path, gt_path: Path) -> pd.DataFrame:
    """Nạp cảnh báo thật từ Alertmanager webhook và gán nhãn Ground Truth theo mốc gieo lỗi thật."""
    import json

    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cảnh báo thật: {input_path}")

    if input_path.suffix.lower() == ".json":
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw["alerts"] if isinstance(raw, dict) and "alerts" in raw else raw)
    else:
        df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError(f"File {input_path} không có cảnh báo nào.")

    # Gán nhãn ground_truth_incident_id dựa trên mốc thời gian gieo sự cố thật
    if "ground_truth_incident_id" not in df.columns and gt_path.exists():
        gt_events = json.loads(gt_path.read_text(encoding="utf-8"))
        ts_series = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        gt_ids = []
        is_roots = []
        for idx, ts in enumerate(ts_series):
            matched_id = "noise"
            matched_root = False
            inst = str(df.iloc[idx].get("instance", ""))
            for ev in gt_events:
                t_start = pd.to_datetime(ev["started_at"], utc=True) - pd.Timedelta(seconds=10)
                t_end = pd.to_datetime(ev["ended_at"], utc=True) + pd.Timedelta(seconds=25)
                if pd.notna(ts) and t_start <= ts <= t_end:
                    matched_id = ev["incident_id"]
                    if ev.get("root_device", "") in inst:
                        matched_root = True
                    break
            gt_ids.append(matched_id)
            is_roots.append(matched_root)
        df["ground_truth_incident_id"] = gt_ids
        df["is_root_cause"] = is_roots

    return df


def plot_comparison_chart(report: dict, output_path: Path) -> None:
    """Vẽ biểu đồ so sánh các chỉ số giữa 3 phương pháp và lưu thành file PNG."""
    try:
        m_rule = report["baseline_rulebased"].get("clustering_metrics", {})
        m_tfidf = report["baseline_tfidf"].get("clustering_metrics", {})
        m_prop = report["proposed_system"].get("clustering_metrics", {})

        metrics = ["Reduction Rate (%)", "Recall", "Purity", "ARI", "NMI"]
        values_rule = [
            m_rule.get("alert_reduction_rate", 0),
            m_rule.get("incident_recall", 0) * 100,
            m_rule.get("clustering_purity", 0) * 100,
            m_rule.get("adjusted_rand_index", 0) * 100,
            m_rule.get("normalized_mutual_info", 0) * 100,
        ]
        values_tfidf = [
            m_tfidf.get("alert_reduction_rate", 0),
            m_tfidf.get("incident_recall", 0) * 100,
            m_tfidf.get("clustering_purity", 0) * 100,
            m_tfidf.get("adjusted_rand_index", 0) * 100,
            m_tfidf.get("normalized_mutual_info", 0) * 100,
        ]
        values_prop = [
            m_prop.get("alert_reduction_rate", 0),
            m_prop.get("incident_recall", 0) * 100,
            m_prop.get("clustering_purity", 0) * 100,
            m_prop.get("adjusted_rand_index", 0) * 100,
            m_prop.get("normalized_mutual_info", 0) * 100,
        ]

        x = np.arange(len(metrics))
        width = 0.25

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(x - width, values_rule, width, label="Baseline 1 (Rule-based)", color="#94A3B8")
        ax.bar(x, values_tfidf, width, label="Baseline 2 (TF-IDF + ML)", color="#64748B")
        ax.bar(x + width, values_prop, width, label="Proposed System (Embedding + LLM)", color="#10B981")

        ax.set_ylabel("Điểm số (%)")
        ax.set_title("So sánh Hiệu năng giữa các Phương pháp (Đề tài B3)")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.7)

        plt.tight_layout()
        chart_file = output_path / "metrics_comparison.png"
        plt.savefig(chart_file, dpi=300)
        plt.close()
        logger.info("Đã lưu biểu đồ so sánh: %s", chart_file)
    except Exception as exc:
        logger.warning("Không thể vẽ biểu đồ matplotlib: %s", exc)


def main() -> None:
    args = parse_arguments()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  AIOPS EXPERIMENT RUNNER - ĐỀ TÀI B3 (NT539.R11)")
    print("=" * 70)
    print(f"• Kịch bản kiểm thử: {args.scenario}")
    print(f"• LLM Provider:      {args.llm_provider} ({args.llm_model})")
    print("• Clustering: frozen optimized configuration (explicit flags override)")
    print(f"• Tỷ lệ Nhiễu:       {args.noise_ratio}")
    print(f"• Thư mục kết quả:   {output_dir}")
    print("-" * 70)

    # 1. Nạp cảnh báo thật từ Lab Docker HOẶC sinh dữ liệu kiểm thử
    if args.input_file:
        print(f"[1/3] Đang nạp cảnh báo THẬT từ hạ tầng lab: {args.input_file} ...")
        alerts_df = load_real_alerts_with_gt(Path(args.input_file), Path(args.ground_truth_file))
    else:
        generator = AlertGenerator(seed=42, noise_ratio=args.noise_ratio)
        if args.scenario.upper() == "ALL":
            print("[1/3] Đang sinh luồng cảnh báo Benchmark toàn diện...")
            alerts_df = generator.generate_full_benchmark()
        else:
            print(f"[1/3] Đang sinh cảnh báo cho kịch bản '{args.scenario}'...")
            alerts_df = generator.generate_single_scenario(args.scenario)

    print(f"-> Tổng số cảnh báo cần xử lý: {len(alerts_df)}")

    # 2. Khởi tạo Pipeline & Thực thi thực nghiệm
    print("[2/3] Khởi chạy Pipeline AIOps và đánh giá đối chứng 3 hệ thống...")
    overrides = {}
    if args.alpha is not None:
        overrides["alpha"] = args.alpha
    if args.tau is not None:
        overrides["tau_seconds"] = args.tau
    config = PipelineConfig.from_optimized(
        **overrides,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        enable_llm=not args.no_llm,
        output_dir=str(output_dir),
    )
    print("Clustering config:", config.clustering_config())
    pipeline = AlertPipeline(config)
    report = pipeline.run_full_comparison(alerts_df)
    if args.input_file:
        import hashlib
        report["input_file_sha256"] = hashlib.sha256(Path(args.input_file).read_bytes()).hexdigest()

    # 3. Xuất kết quả
    print("[3/3] Xuất báo cáo, bảng Markdown và biểu đồ...")
    pipeline.export_results(report, output_dir=output_dir)
    plot_comparison_chart(report, output_dir)

    # In bảng so sánh trực tiếp ra Console
    print("\n" + "=" * 70)
    print("  KẾT QUẢ ĐỐI CHỨNG ĐỊNH LƯỢNG (EVALUATION MATRIX)")
    print("=" * 70)
    table_rows = report.get("comparison_summary", {}).get("metrics_table", [])
    format_str = "{:<30} | {:<20} | {:<22} | {:<25}"
    print(format_str.format("Chỉ số", "Rule-Based", "TF-IDF + ML", "Proposed (AI+LLM)"))
    print("-" * 105)
    for row in table_rows:
        print(format_str.format(
            row["metric"],
            row["baseline_rulebased"],
            row["baseline_tfidf"],
            row["proposed_system"],
        ))
    print("=" * 105)
    print(f"\n[DONE] Hoàn tất! Báo cáo đầy đủ đã được lưu tại: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

