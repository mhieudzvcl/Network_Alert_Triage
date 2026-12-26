# -*- coding: utf-8 -*-
"""
Main Pipeline - Điều phối toàn bộ quy trình AIOps Alert Clustering and Prioritization
===================================================================================

Kết nối các thành phần:
1. Data Preprocessing & Embedding (Tiền xử lý & Trích xuất đặc trưng)
2. Hybrid Clustering (Phân cụm kết hợp Ngữ nghĩa & Thời gian)
3. LLM Reasoning (Phân tích nguyên nhân gốc, Gán độ ưu tiên & Tóm tắt sự cố)
4. Baseline Systems (Rule-based và TF-IDF)
5. Comprehensive Evaluation (Đánh giá định lượng & So sánh)
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.clustering.baseline_clustering import RuleBasedClustering, TFIDFClustering
from src.clustering.temporal_clustering import TemporalClustering
from src.clustering.incident_refinement import refine_incidents
from src.evaluation.metrics import (
    ClusteringEvaluator,
    ClusteringMetrics,
    ComparisonReport,
    LLMMetrics,
)
from src.llm.llm_client import IncidentAnalysis, LLMClient, TriageReport
from src.llm.mock_llm import MockLLMClient
from src.preprocessing.preprocessor import AlertPreprocessor

logger = logging.getLogger(__name__)


# =============================================================================
# Pipeline Configuration Dataclass
# =============================================================================

@dataclass
class PipelineConfig:
    """Cấu hình toàn bộ tham số cho Pipeline AIOps."""

    # Hybrid distance weights / Trọng số khoảng cách kết hợp
    alpha: float = 0.40  # Trọng số ngữ nghĩa (0.0 đến 1.0), 1-alpha là thời gian
    tau_seconds: Optional[float] = None  # None = tự thích nghi theo dải thời gian [30s, 300s]

    # HDBSCAN clustering parameters / Tham số phân cụm HDBSCAN
    min_cluster_size: int = 4
    min_samples: int = 2
    cluster_selection_epsilon: float = 0.0
    noise_reassign_threshold: float = 0.55

    # Optional incident refinement (disabled unless explicitly enabled)
    refine_incidents_enabled: bool = False
    refine_gap_seconds: float = 30.0
    refine_max_span_seconds: float = 120.0
    refine_max_distance: float = 0.65

    # Rule-based baseline parameters
    rule_time_window_seconds: float = 300.0

    # TF-IDF baseline parameters
    tfidf_max_features: int = 500
    tfidf_eps: float = 0.5
    tfidf_min_samples: int = 2

    # LLM settings
    llm_provider: str = "mock"  # "mock" | "gemini" | "openai" | "ollama"
    llm_model: str = "gemini-3.8-flash"
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    enable_llm: bool = True

    # Output directory
    output_dir: str = "results"

    @classmethod
    def from_optimized(cls, **overrides):
        """Load verified parameters from the single shared configuration."""
        path = Path(__file__).resolve().parents[1] / "config" / "optimized_clustering.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        params = {
            "alpha": raw["alpha"], "tau_seconds": raw["tau_seconds"],
            "min_cluster_size": raw["min_cluster_size"], "min_samples": raw["min_samples"],
            "noise_reassign_threshold": raw["noise_reassign_threshold"],
            "refine_incidents_enabled": True,
            "refine_gap_seconds": raw["gap_seconds"],
            "refine_max_span_seconds": raw["max_span_seconds"],
            "refine_max_distance": raw["max_distance"],
        }
        params.update(overrides)
        return cls(**params)

    def clustering_config(self):
        return {
            "alpha": self.alpha, "tau_seconds": self.tau_seconds,
            "min_cluster_size": self.min_cluster_size, "min_samples": self.min_samples,
            "noise_reassign_threshold": self.noise_reassign_threshold,
            "refine_incidents_enabled": self.refine_incidents_enabled,
            "gap_seconds": self.refine_gap_seconds,
            "max_span_seconds": self.refine_max_span_seconds,
            "max_distance": self.refine_max_distance,
        }


# =============================================================================
# Alert Pipeline Class
# =============================================================================

class AlertPipeline:
    """
    Bộ điều phối toàn diện cho bài toán Gom nhóm và Ưu tiên Cảnh báo (B3).
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig.from_optimized()
        self.preprocessor = AlertPreprocessor()
        self.evaluator = ClusteringEvaluator()

        # Khởi tạo LLM Client tương ứng
        if self.config.llm_provider.lower() == "mock":
            self.llm_client: Union[LLMClient, MockLLMClient] = MockLLMClient(
                provider="mock",
                model=self.config.llm_model,
            )
        else:
            provider_l = self.config.llm_provider.lower()
            llm_cfg: Dict[str, str] = {
                "LLM_PROVIDER": provider_l,
            }
            # Chỉ ghi đè LLM_MODEL nếu hợp lệ với provider (tránh truyền nhầm gemini-* sang groq/openai/ollama)
            if self.config.llm_model and not (
                provider_l != "gemini" and self.config.llm_model.startswith("gemini-")
            ):
                llm_cfg["LLM_MODEL"] = self.config.llm_model
            if self.config.llm_api_key:
                llm_cfg["LLM_API_KEY"] = self.config.llm_api_key
            if self.config.llm_base_url:
                llm_cfg["LLM_BASE_URL"] = self.config.llm_base_url
            self.llm_client = LLMClient(config=llm_cfg)

        logger.info(
            "AlertPipeline initialized with provider: %s, alpha: %.2f",
            self.config.llm_provider,
            self.config.alpha,
        )

    def run_proposed_system(
        self,
        alerts_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Thực thi Hệ thống Đề xuất (Proposed System):
        Embedding + Temporal Distance + HDBSCAN + LLM Reasoning.
        """
        start_time = time.monotonic()
        df = alerts_df.copy().reset_index(drop=True)
        n_alerts = len(df)

        if n_alerts == 0:
            raise ValueError("alerts_df trống, không thể thực thi pipeline.")

        logger.info("Chạy Proposed System trên %d alerts...", n_alerts)

        # 1. Tiền xử lý & Trích xuất đặc trưng
        prep_df = self.preprocessor.preprocess(df)
        embeddings = self.preprocessor.compute_embeddings(self.preprocessor.texts)
        timestamps = self.preprocessor.timestamps

        # 2. Tính ma trận khoảng cách kết hợp (Hybrid Distance Matrix)
        combined_dist = self.preprocessor.compute_combined_distance_matrix(
            embeddings=embeddings,
            timestamps=timestamps,
            alpha=self.config.alpha,
            tau_seconds=self.config.tau_seconds,
        )

        # 3. Phân cụm với Temporal HDBSCAN
        clusterer = TemporalClustering(
            min_cluster_size=self.config.min_cluster_size,
            min_samples=self.config.min_samples,
            cluster_selection_epsilon=self.config.cluster_selection_epsilon,
            noise_reassign_threshold=self.config.noise_reassign_threshold,
        )
        clusterer.fit(combined_dist, metadata=prep_df)
        if self.config.refine_incidents_enabled:
            clusterer.labels_ = refine_incidents(
                clusterer.labels_, prep_df, combined_dist,
                gap_seconds=self.config.refine_gap_seconds,
                max_span_seconds=self.config.refine_max_span_seconds,
                max_distance=self.config.refine_max_distance,
            )
            clusterer.n_clusters_ = len(set(clusterer.labels_) - {-1})
            # HDBSCAN probabilities no longer correspond to refined labels.
            clusterer.probabilities_ = None
        predicted_labels = clusterer.labels_
        clusters_map = clusterer.get_clusters()

        # 4. Phân tích nguyên nhân gốc & Tóm tắt bằng LLM cho từng cụm
        incidents: List[IncidentAnalysis] = []
        cluster_summaries: List[Dict[str, Any]] = []
        llm_incident_timings = []
        llm_batch = None

        if self.config.enable_llm:
            for cid, alert_indices in sorted(clusters_map.items()):
                if cid == -1 and len(alert_indices) > 0:
                    # Cụm nhiễu, xử lý riêng hoặc bỏ qua triage khẩn cấp
                    continue

                # Chỉ giữ các trường cảnh báo thực tế (tránh lộ nhãn ground truth và giảm token)
                _ALERT_COLS = ("alert_id", "timestamp", "alert_name", "severity", "instance", "source", "description")
                cluster_alerts = [
                    {k: df.iloc[i][k] for k in _ALERT_COLS if k in df.columns}
                    for i in alert_indices[:25]
                ]
                llm_started = time.monotonic()
                analysis = self.llm_client.analyze_cluster(
                    cluster_alerts,
                    cluster_id=f"cluster_{cid}",
                )
                attempts = 1

                if (
                    self.config.llm_provider != "mock"
                    and (
                        analysis.llm_provider == "rule_based_fallback"
                        or (
                            isinstance(analysis.raw_reasoning, dict)
                            and analysis.raw_reasoning.get("parse_method") == "regex_fallback"
                        )
                        or not str(analysis.root_cause or "").strip()
                        or not str(analysis.incident_summary or "").strip()
                        or not analysis.remediation_steps
                        or analysis.priority not in ("P1", "P2", "P3", "P4")
                    )
                ):
                    logger.warning(
                        "Retrying LLM for cluster %s after 30 seconds", cid
                    )

                    time.sleep(30)
                    attempts += 1

                    analysis = self.llm_client.analyze_cluster(
                        cluster_alerts,
                        cluster_id=f"cluster_{cid}",
                    )

                llm_incident_timings.append({
                    "attempts": attempts,
                    "cluster_id": analysis.cluster_id,
                    "latency_seconds": round(time.monotonic() - llm_started, 3),
                })
                incidents.append(analysis)
                cluster_summaries.append(analysis.to_dict())

            # Báo cáo tổng thể Triage ca trực
            batch_started = time.monotonic()
            triage_report = self.llm_client.batch_triage(incidents=incidents)
            batch_usage = getattr(triage_report, "token_usage", None)
            llm_batch = {
                "latency_seconds": round(time.monotonic() - batch_started, 3),
                "total_tokens": getattr(batch_usage, "total_tokens", 0),
            }
        else:
            triage_report = None

        elapsed_seconds = round(time.monotonic() - start_time, 3)

        # 5. Đánh giá chất lượng nếu có nhãn Ground Truth
        clustering_metrics: Optional[ClusteringMetrics] = None
        llm_metrics: Optional[LLMMetrics] = None

        if "ground_truth_incident_id" in df.columns:
            gt_labels = self._encode_labels(df["ground_truth_incident_id"])
            root_indices = df.index[df.get("is_root_cause", pd.Series(False, index=df.index)) == True].tolist()

            clustering_metrics = self.evaluator.evaluate_clustering(
                predicted_labels=predicted_labels,
                ground_truth_labels=gt_labels,
                root_cause_indices=root_indices,
            )

        result = {
            "system_name": "Proposed System (Embedding + HDBSCAN + LLM)",
            "n_alerts": n_alerts,
            "n_clusters": clusterer.n_clusters_,
            "tau_seconds_used": round(float(self.preprocessor.last_tau_seconds), 2),
            "predicted_labels": predicted_labels.tolist(),
            "clusters_map": {str(k): v for k, v in clusters_map.items()},
            "incidents": [inc.to_dict() for inc in incidents],
            "triage_report": triage_report.to_dict() if triage_report else None,
            "clustering_metrics": clustering_metrics.to_dict() if clustering_metrics else None,
            "llm_metrics": llm_metrics.to_dict() if llm_metrics else None,
            "clustering_config": self.config.clustering_config(),
            "llm_requested": self.config.llm_provider if self.config.enable_llm else "disabled",
            "llm_usage": self.llm_client.get_usage_report() if self.config.enable_llm and isinstance(self.llm_client, LLMClient) else None,
            "llm_incident_timings": llm_incident_timings,
            "llm_batch": llm_batch,
            "execution_time_seconds": elapsed_seconds,
        }
        return result

    def run_baseline_rulebased(
        self,
        alerts_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Thực thi Hệ thống Baseline 1: Rule-based Clustering (Truyền thống không LLM).
        Gom nhóm theo: Cùng thiết bị (instance) + Khung thời gian (time_window).
        """
        start_time = time.monotonic()
        df = alerts_df.copy().reset_index(drop=True)
        n_alerts = len(df)

        logger.info("Chạy Baseline Rule-based trên %d alerts...", n_alerts)

        baseline = RuleBasedClustering(
            time_window_seconds=self.config.rule_time_window_seconds
        )
        baseline.fit(metadata=df)
        predicted_labels = baseline.labels_
        clusters_map = baseline.get_clusters()
        summaries = baseline.get_all_cluster_summaries()

        elapsed_seconds = round(time.monotonic() - start_time, 3)

        clustering_metrics: Optional[ClusteringMetrics] = None
        if "ground_truth_incident_id" in df.columns:
            gt_labels = self._encode_labels(df["ground_truth_incident_id"])
            root_indices = df.index[df.get("is_root_cause", pd.Series(False, index=df.index)) == True].tolist()
            clustering_metrics = self.evaluator.evaluate_clustering(
                predicted_labels=predicted_labels,
                ground_truth_labels=gt_labels,
                root_cause_indices=root_indices,
            )

        return {
            "system_name": "Baseline 1: Rule-Based (Same Device + 5m Window)",
            "n_alerts": n_alerts,
            "n_clusters": baseline.n_clusters_,
            "predicted_labels": predicted_labels.tolist(),
            "clusters_map": {str(k): v for k, v in clusters_map.items()},
            "summaries": summaries,
            "clustering_metrics": clustering_metrics.to_dict() if clustering_metrics else None,
            "execution_time_seconds": elapsed_seconds,
        }

    def run_baseline_tfidf(
        self,
        alerts_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Thực thi Hệ thống Baseline 2: TF-IDF + DBSCAN (Machine Learning cổ điển không LLM).
        """
        start_time = time.monotonic()
        df = alerts_df.copy().reset_index(drop=True)
        n_alerts = len(df)

        logger.info("Chạy Baseline TF-IDF trên %d alerts...", n_alerts)

        baseline = TFIDFClustering(
            tfidf_max_features=self.config.tfidf_max_features,
            dbscan_eps=self.config.tfidf_eps,
            dbscan_min_samples=self.config.tfidf_min_samples,
        )
        baseline.fit(metadata=df)
        predicted_labels = baseline.labels_
        clusters_map = baseline.get_clusters()
        summaries = baseline.get_all_cluster_summaries()

        elapsed_seconds = round(time.monotonic() - start_time, 3)

        clustering_metrics: Optional[ClusteringMetrics] = None
        if "ground_truth_incident_id" in df.columns:
            gt_labels = self._encode_labels(df["ground_truth_incident_id"])
            root_indices = df.index[df.get("is_root_cause", pd.Series(False, index=df.index)) == True].tolist()
            clustering_metrics = self.evaluator.evaluate_clustering(
                predicted_labels=predicted_labels,
                ground_truth_labels=gt_labels,
                root_cause_indices=root_indices,
            )

        return {
            "system_name": "Baseline 2: TF-IDF + DBSCAN (Classical ML)",
            "n_alerts": n_alerts,
            "n_clusters": baseline.n_clusters_,
            "predicted_labels": predicted_labels.tolist(),
            "clusters_map": {str(k): v for k, v in clusters_map.items()},
            "summaries": summaries,
            "clustering_metrics": clustering_metrics.to_dict() if clustering_metrics else None,
            "execution_time_seconds": elapsed_seconds,
        }

    def run_full_comparison(
        self,
        alerts_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Chạy toàn bộ 3 hệ thống song song trên cùng tập dữ liệu
        và xuất bảng so sánh chi tiết.
        """
        logger.info("=" * 60)
        logger.info("BẮT ĐẦU THỬ NGHIỆM ĐỐI CHỨNG TOÀN DIỆN (FULL COMPARISON)")
        logger.info("=" * 60)

        # Chạy từng phương pháp
        proposed_res = self.run_proposed_system(alerts_df)
        rule_res = self.run_baseline_rulebased(alerts_df)
        tfidf_res = self.run_baseline_tfidf(alerts_df)

        # Tạo đối chiếu so sánh
        comparison_table = self._build_comparison_table(
            proposed=proposed_res,
            rule=rule_res,
            tfidf=tfidf_res,
        )

        full_report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_alerts": len(alerts_df),
            "proposed_system": proposed_res,
            "baseline_rulebased": rule_res,
            "baseline_tfidf": tfidf_res,
            "comparison_summary": comparison_table,
        }

        return full_report

    @staticmethod
    def _encode_labels(series: pd.Series) -> List[int]:
        """Mã hóa nhãn dạng chuỗi sang mảng số nguyên (-1 cho noise)."""
        mapping: Dict[Any, int] = {}
        next_id = 0
        encoded: List[int] = []
        for val in series:
            if str(val).strip().lower() == "noise":
                encoded.append(-1)
                continue
            if val not in mapping:
                mapping[val] = next_id
                next_id += 1
            encoded.append(mapping[val])
        return encoded

    def _build_comparison_table(
        self,
        proposed: Dict[str, Any],
        rule: Dict[str, Any],
        tfidf: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Xây dựng bảng tổng kết số liệu so sánh giữa 3 phương pháp."""
        m_prop = proposed.get("clustering_metrics") or {}
        m_rule = rule.get("clustering_metrics") or {}
        m_tfidf = tfidf.get("clustering_metrics") or {}

        metrics_list = [
            ("Alert Reduction Rate (%)", "alert_reduction_rate", "{:.2f}%"),
            ("Incident Recall", "incident_recall", "{:.4f}"),
            ("Incident Precision", "incident_precision", "{:.4f}"),
            ("Clustering Purity", "clustering_purity", "{:.4f}"),
            ("Adjusted Rand Index (ARI)", "adjusted_rand_index", "{:.4f}"),
            ("Normalized Mutual Info (NMI)", "normalized_mutual_info", "{:.4f}"),
            ("Execution Time (s)", "execution_time_seconds", "{:.3f}s"),
        ]

        table_rows = []
        for label, key, fmt in metrics_list:
            if key == "execution_time_seconds":
                v_prop = proposed.get(key, 0.0)
                v_rule = rule.get(key, 0.0)
                v_tfidf = tfidf.get(key, 0.0)
            else:
                v_prop = m_prop.get(key, 0.0)
                v_rule = m_rule.get(key, 0.0)
                v_tfidf = m_tfidf.get(key, 0.0)

            table_rows.append({
                "metric": label,
                "baseline_rulebased": fmt.format(v_rule),
                "baseline_tfidf": fmt.format(v_tfidf),
                "proposed_system": fmt.format(v_prop),
            })

        return {
            "metrics_table": table_rows,
            "detected_clusters": {
                "rulebased": rule.get("n_clusters", 0),
                "tfidf": tfidf.get("n_clusters", 0),
                "proposed": proposed.get("n_clusters", 0),
            },
        }

    def export_results(
        self,
        report: Dict[str, Any],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Xuất toàn bộ kết quả phân tích và bảng số liệu ra thư mục kết quả."""
        out_path = Path(output_dir or self.config.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Lưu full report JSON
        json_file = out_path / "full_experiment_report.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # 2. Lưu bảng so sánh sang Markdown
        md_file = out_path / "comparison_summary.md"
        comp = report.get("comparison_summary", {})
        rows = comp.get("metrics_table", [])

        md_content = [
            "# BẢNG ĐỐI CHỨNG HIỆU NĂNG HỆ THỐNG AIOPS (ĐỀ TÀI B3)\n",
            f"**Thời gian chạy:** {report.get('timestamp')}  ",
            f"**Tổng số cảnh báo thử nghiệm:** {report.get('total_alerts')}  \n",
            "| Chỉ số đánh giá | Baseline 1 (Rule-Based) | Baseline 2 (TF-IDF + ML) | Proposed (Embedding + LLM) |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for r in rows:
            md_content.append(
                f"| **{r['metric']}** | {r['baseline_rulebased']} | {r['baseline_tfidf']} | **{r['proposed_system']}** |"
            )

        with open(md_file, "w", encoding="utf-8") as f:
            f.write("\n".join(md_content) + "\n")

        logger.info("Đã xuất báo cáo thử nghiệm ra: %s và %s", json_file, md_file)
        return out_path

