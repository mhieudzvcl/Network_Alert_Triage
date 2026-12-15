# -*- coding: utf-8 -*-
"""
Evaluation Metrics Module - Module đánh giá chất lượng hệ thống
================================================================

Cung cấp các phương thức đánh giá toàn diện cho:
- Chất lượng phân cụm (Clustering Quality): ARI, NMI, V-Measure, Purity, ...
- Chất lượng đầu ra LLM (LLM Output Quality): Root Cause Accuracy, Hallucination, ...
- So sánh hệ thống (System Comparison): Statistical testing, LaTeX tables, ...

Provides comprehensive evaluation methods for:
- Clustering Quality: ARI, NMI, V-Measure, Purity, Alert Reduction Rate, ...
- LLM Output Quality: Root Cause Accuracy, Priority Accuracy, Hallucination Detection, ...
- System Comparison: Statistical significance testing, LaTeX table generation, ...
"""

from __future__ import annotations

import json
import logging
import os
import re
import textwrap
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Scikit-learn clustering metrics / Các chỉ số phân cụm từ scikit-learn
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
)

# Statistical tests / Kiểm định thống kê
from scipy import stats

logger = logging.getLogger(__name__)


# =============================================================================
#  Data Classes - Các lớp dữ liệu kết quả đánh giá
# =============================================================================


@dataclass
class ClusteringMetrics:
    """Chứa tất cả chỉ số chất lượng phân cụm / All clustering quality metrics.

    Attributes:
        alert_reduction_rate: Tỷ lệ giảm cảnh báo (%)
        incident_recall: Recall theo incident
        incident_precision: Precision theo incident
        clustering_purity: Độ thuần khiết phân cụm
        adjusted_rand_index: Adjusted Rand Index (ARI)
        normalized_mutual_info: Normalized Mutual Information (NMI)
        v_measure: V-Measure
        homogeneity: Homogeneity score
        completeness: Completeness score
        root_cause_detection_rate: Tỷ lệ phát hiện nguyên nhân gốc
        n_alerts: Tổng số cảnh báo
        n_clusters: Số cụm được phát hiện
        n_noise: Số cảnh báo nhiễu (noise, label=-1)
    """

    alert_reduction_rate: float = 0.0
    incident_recall: float = 0.0
    incident_precision: float = 0.0
    clustering_purity: float = 0.0
    adjusted_rand_index: float = 0.0
    normalized_mutual_info: float = 0.0
    v_measure: float = 0.0
    homogeneity: float = 0.0
    completeness: float = 0.0
    root_cause_detection_rate: float = 0.0
    n_alerts: int = 0
    n_clusters: int = 0
    n_noise: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển sang dict / Convert to dictionary."""
        return asdict(self)

    def summary_str(self) -> str:
        """Tạo chuỗi tóm tắt / Generate summary string."""
        lines = [
            "=== Clustering Metrics / Chỉ số phân cụm ===",
            f"  Alerts / Cảnh báo:           {self.n_alerts}",
            f"  Clusters / Cụm:              {self.n_clusters}",
            f"  Noise points / Nhiễu:        {self.n_noise}",
            f"  Alert Reduction Rate:         {self.alert_reduction_rate:.2f}%",
            f"  Incident Recall:              {self.incident_recall:.4f}",
            f"  Incident Precision:           {self.incident_precision:.4f}",
            f"  Clustering Purity:            {self.clustering_purity:.4f}",
            f"  Adjusted Rand Index (ARI):    {self.adjusted_rand_index:.4f}",
            f"  Normalized Mutual Info (NMI): {self.normalized_mutual_info:.4f}",
            f"  V-Measure:                    {self.v_measure:.4f}",
            f"  Homogeneity:                  {self.homogeneity:.4f}",
            f"  Completeness:                 {self.completeness:.4f}",
            f"  Root Cause Detection Rate:    {self.root_cause_detection_rate:.4f}",
        ]
        return "\n".join(lines)


@dataclass
class LLMMetrics:
    """Chứa tất cả chỉ số chất lượng đầu ra LLM / All LLM output quality metrics.

    Attributes:
        root_cause_accuracy: Tỷ lệ xác định đúng nguyên nhân gốc
        priority_accuracy: Tỷ lệ gán đúng mức độ ưu tiên
        hallucination_rate: Tỷ lệ ảo giác (đề cập thông tin không có trong input)
        hallucination_details: Chi tiết các ảo giác phát hiện được
        avg_summary_length: Độ dài trung bình (token) của tóm tắt
        actionability_score: Điểm khả thi hành động (heuristic)
        n_incidents_evaluated: Số incident được đánh giá
    """

    root_cause_accuracy: float = 0.0
    priority_accuracy: float = 0.0
    hallucination_rate: float = 0.0
    hallucination_details: List[Dict[str, Any]] = field(default_factory=list)
    avg_summary_length: float = 0.0
    actionability_score: float = 0.0
    n_incidents_evaluated: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển sang dict / Convert to dictionary."""
        return asdict(self)

    def summary_str(self) -> str:
        """Tạo chuỗi tóm tắt / Generate summary string."""
        lines = [
            "=== LLM Output Metrics / Chỉ số đầu ra LLM ===",
            f"  Incidents evaluated / Đánh giá: {self.n_incidents_evaluated}",
            f"  Root Cause Accuracy:             {self.root_cause_accuracy:.4f}",
            f"  Priority Accuracy:               {self.priority_accuracy:.4f}",
            f"  Hallucination Rate:              {self.hallucination_rate:.4f}",
            f"  Avg Summary Length (tokens):      {self.avg_summary_length:.1f}",
            f"  Actionability Score:             {self.actionability_score:.4f}",
        ]
        return "\n".join(lines)


@dataclass
class ComparisonReport:
    """Báo cáo so sánh giữa hai hệ thống / Comparison report between two systems.

    Attributes:
        system_a_name: Tên hệ thống A
        system_b_name: Tên hệ thống B
        system_a_metrics: Chỉ số hệ thống A
        system_b_metrics: Chỉ số hệ thống B
        metric_diffs: Chênh lệch giữa các chỉ số (B - A)
        statistical_tests: Kết quả kiểm định thống kê
        winner: Hệ thống chiến thắng ("A", "B", or "tie")
        latex_table: Bảng LaTeX để dùng trong báo cáo
    """

    system_a_name: str = ""
    system_b_name: str = ""
    system_a_metrics: Dict[str, float] = field(default_factory=dict)
    system_b_metrics: Dict[str, float] = field(default_factory=dict)
    metric_diffs: Dict[str, float] = field(default_factory=dict)
    statistical_tests: Dict[str, Dict[str, float]] = field(default_factory=dict)
    winner: str = "tie"
    latex_table: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển sang dict / Convert to dictionary."""
        return asdict(self)

    def summary_str(self) -> str:
        """Tạo chuỗi tóm tắt / Generate summary string."""
        lines = [
            f"=== Comparison: {self.system_a_name} vs {self.system_b_name} ===",
            f"  Winner / Hệ thống tốt hơn: {self.winner}",
            "",
            "  Metric Differences (B - A):",
        ]
        for metric, diff in self.metric_diffs.items():
            sign = "+" if diff >= 0 else ""
            lines.append(f"    {metric}: {sign}{diff:.4f}")

        if self.statistical_tests:
            lines.append("")
            lines.append("  Statistical Tests / Kiểm định thống kê:")
            for metric, result in self.statistical_tests.items():
                p_val = result.get("p_value", 1.0)
                sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
                lines.append(f"    {metric}: p={p_val:.4f} ({sig})")
        return "\n".join(lines)


# =============================================================================
#  Ground Truth Priority Mapping - Bảng ánh xạ mức độ ưu tiên
# =============================================================================

# Ánh xạ chuẩn từ severity sang priority / Standard severity-to-priority mapping
SEVERITY_PRIORITY_MAP: Dict[str, str] = {
    "critical": "P1",
    "high": "P1",
    "warning": "P2",
    "medium": "P2",
    "info": "P3",
    "low": "P3",
    "informational": "P3",
}

# Từ khóa hành động để đánh giá actionability / Action keywords for actionability scoring
ACTION_KEYWORDS: List[str] = [
    "restart", "khởi động lại",
    "check", "kiểm tra",
    "investigate", "điều tra",
    "replace", "thay thế",
    "scale", "mở rộng",
    "failover", "chuyển đổi dự phòng",
    "rollback", "quay lại",
    "upgrade", "nâng cấp",
    "patch", "vá lỗi",
    "configure", "cấu hình",
    "monitor", "giám sát",
    "increase", "tăng",
    "decrease", "giảm",
    "add", "thêm",
    "remove", "xóa",
    "disable", "vô hiệu hóa",
    "enable", "kích hoạt",
    "reboot", "khởi động lại máy",
    "migrate", "di chuyển",
    "backup", "sao lưu",
    "restore", "khôi phục",
    "verify", "xác minh",
    "update", "cập nhật",
    "clear", "xóa cache",
    "flush", "xả",
    "optimize", "tối ưu",
    "allocate", "cấp phát",
    "apply", "áp dụng",
    "deploy", "triển khai",
    "run", "chạy",
    "execute", "thực thi",
]


# =============================================================================
#  Clustering Evaluator - Bộ đánh giá phân cụm
# =============================================================================


class ClusteringEvaluator:
    """Bộ đánh giá toàn diện cho hệ thống phân cụm và ưu tiên cảnh báo.

    Comprehensive evaluator for the Alert Clustering and Prioritization system.
    Computes clustering quality metrics, LLM output quality metrics,
    and supports system-to-system comparison with statistical testing.
    """

    def __init__(self, severity_priority_map: Optional[Dict[str, str]] = None) -> None:
        """Khởi tạo bộ đánh giá / Initialize evaluator.

        Args:
            severity_priority_map: Bảng ánh xạ severity -> priority tùy chỉnh.
                                   Custom severity-to-priority mapping.
                                   Defaults to SEVERITY_PRIORITY_MAP.
        """
        self.severity_priority_map = severity_priority_map or SEVERITY_PRIORITY_MAP
        logger.info("ClusteringEvaluator initialized / Đã khởi tạo bộ đánh giá.")

    # -------------------------------------------------------------------------
    #  Clustering Quality Metrics / Chỉ số chất lượng phân cụm
    # -------------------------------------------------------------------------

    def evaluate_clustering(
        self,
        predicted_labels: Sequence[int],
        ground_truth_labels: Sequence[int],
        root_cause_indices: Optional[List[int]] = None,
        predicted_root_cause_indices: Optional[List[int]] = None,
    ) -> ClusteringMetrics:
        """Đánh giá chất lượng phân cụm / Evaluate clustering quality.

        Tính toàn bộ chỉ số bao gồm: Alert Reduction Rate, Incident Recall/Precision,
        Clustering Purity, ARI, NMI, V-Measure, Root Cause Detection Rate.

        Computes all clustering metrics including: Alert Reduction Rate, Incident
        Recall/Precision, Clustering Purity, ARI, NMI, V-Measure, Root Cause Detection Rate.

        Args:
            predicted_labels: Nhãn cụm dự đoán cho từng alert. -1 = noise.
                              Predicted cluster labels for each alert.
            ground_truth_labels: Nhãn incident thực tế cho từng alert.
                                 Ground truth incident labels for each alert.
            root_cause_indices: Danh sách chỉ mục alert là root cause thực tế.
                                Indices of alerts that are actual root causes.
            predicted_root_cause_indices: Danh sách chỉ mục alert được dự đoán là root cause.
                                          Indices of alerts predicted as root causes.

        Returns:
            ClusteringMetrics chứa tất cả chỉ số / containing all metrics.

        Raises:
            ValueError: Nếu kích thước mảng không khớp / if array sizes don't match.
        """
        pred = np.asarray(predicted_labels)
        gt = np.asarray(ground_truth_labels)

        if len(pred) != len(gt):
            raise ValueError(
                f"Predicted ({len(pred)}) and ground truth ({len(gt)}) label arrays "
                f"must have the same length. / Mảng nhãn dự đoán và thực tế phải cùng kích thước."
            )

        n_alerts = len(pred)
        if n_alerts == 0:
            logger.warning("Empty label arrays provided. / Mảng nhãn rỗng.")
            return ClusteringMetrics()

        # Xác định các cụm (bỏ qua noise=-1) / Identify clusters (ignore noise=-1)
        non_noise_mask = pred >= 0
        unique_clusters = set(pred[non_noise_mask].tolist())
        n_clusters = len(unique_clusters)
        n_noise = int(np.sum(~non_noise_mask))

        # 1. Alert Reduction Rate / Tỷ lệ giảm cảnh báo
        alert_reduction_rate = self._alert_reduction_rate(n_alerts, n_clusters)

        # 2. Incident Recall & Precision / Recall và Precision theo incident
        incident_recall, incident_precision = self._incident_recall_precision(
            pred, gt, unique_clusters
        )

        # 3. Clustering Purity / Độ thuần khiết phân cụm
        clustering_purity = self._clustering_purity(pred, gt, unique_clusters)

        # Lọc noise cho các chỉ số cần cả hai nhãn hợp lệ
        # Filter noise for metrics that need both labels valid
        if n_noise > 0 and non_noise_mask.sum() > 1:
            gt_filtered = gt[non_noise_mask]
            pred_filtered = pred[non_noise_mask]
        else:
            gt_filtered = gt
            pred_filtered = pred

        # 4-6. ARI, NMI, V-Measure
        ari = float(adjusted_rand_score(gt_filtered, pred_filtered))
        nmi = float(normalized_mutual_info_score(gt_filtered, pred_filtered))
        v_meas = float(v_measure_score(gt_filtered, pred_filtered))
        homo = float(homogeneity_score(gt_filtered, pred_filtered))
        comp = float(completeness_score(gt_filtered, pred_filtered))

        # 7. Root Cause Detection Rate / Tỷ lệ phát hiện nguyên nhân gốc
        rcdr = self._root_cause_detection_rate(
            pred, gt, root_cause_indices, predicted_root_cause_indices
        )

        metrics = ClusteringMetrics(
            alert_reduction_rate=alert_reduction_rate,
            incident_recall=incident_recall,
            incident_precision=incident_precision,
            clustering_purity=clustering_purity,
            adjusted_rand_index=ari,
            normalized_mutual_info=nmi,
            v_measure=v_meas,
            homogeneity=homo,
            completeness=comp,
            root_cause_detection_rate=rcdr,
            n_alerts=n_alerts,
            n_clusters=n_clusters,
            n_noise=n_noise,
        )

        logger.info("Clustering evaluation complete. / Hoàn tất đánh giá phân cụm.")
        logger.debug(metrics.summary_str())
        return metrics

    @staticmethod
    def _alert_reduction_rate(n_alerts: int, n_incidents: int) -> float:
        """Tỷ lệ giảm cảnh báo: (N_alerts - N_incidents) / N_alerts * 100%.

        Alert Reduction Rate = (Total alerts - Number of resulting incidents) / Total alerts × 100%.
        """
        if n_alerts == 0:
            return 0.0
        return (n_alerts - n_incidents) / n_alerts * 100.0

    @staticmethod
    def _incident_recall_precision(
        pred: np.ndarray,
        gt: np.ndarray,
        unique_clusters: set,
    ) -> Tuple[float, float]:
        """Tính Incident Recall và Precision.

        Incident Recall: Tỷ lệ incident thực tế được phát hiện.
        Một GT incident được coi là "detected" nếu ít nhất 1 alert của nó nằm trong
        một cụm mà đa số alert thuộc incident đó.

        Incident Precision: Tỷ lệ cụm dự đoán tương ứng với 1 incident thực.
        Một cụm là "pure" nếu >50% alert trong đó thuộc cùng 1 GT incident.

        A GT incident is "detected" if at least one of its alerts appears in a
        cluster where the majority of alerts belong to that incident.
        A predicted cluster "corresponds to a real incident" if >50% of its alerts
        belong to the same GT incident.
        """
        if len(unique_clusters) == 0:
            return (0.0, 0.0)

        gt_incidents = {g for g in gt.tolist() if g >= 0}
        if not gt_incidents:
            gt_incidents = set(gt.tolist())

        # Xây dựng ánh xạ cụm → GT incidents / Build cluster → GT incident mapping
        cluster_dominant_incident: Dict[int, int] = {}
        pure_cluster_count = 0

        for cid in unique_clusters:
            cluster_mask = pred == cid
            gt_in_cluster = gt[cluster_mask]
            counter = Counter(gt_in_cluster.tolist())
            dominant_incident, dominant_count = counter.most_common(1)[0]
            cluster_dominant_incident[cid] = dominant_incident

            # Cụm "thuần" nếu >50% thuộc 1 incident / Cluster is "pure" if >50% from 1 incident
            if dominant_count / len(gt_in_cluster) > 0.5:
                pure_cluster_count += 1

        # Incident Recall: bao nhiêu GT incidents được detect
        # A GT incident is detected if it is the dominant incident of at least one cluster
        detected_incidents = set(cluster_dominant_incident.values())
        n_gt_incidents = len(gt_incidents)
        incident_recall = len(detected_incidents & gt_incidents) / max(n_gt_incidents, 1)

        # Incident Precision: bao nhiêu cụm tương ứng incident thực
        n_predicted_clusters = len(unique_clusters)
        incident_precision = pure_cluster_count / max(n_predicted_clusters, 1)

        return (incident_recall, incident_precision)

    @staticmethod
    def _clustering_purity(
        pred: np.ndarray,
        gt: np.ndarray,
        unique_clusters: set,
    ) -> float:
        """Tính Clustering Purity.

        Với mỗi cụm, tính tỷ lệ alert thuộc GT incident chiếm đa số.
        Purity = Σ (max_count trong mỗi cụm) / tổng số alert không phải noise.

        For each cluster, compute fraction of alerts from the dominant GT incident.
        Purity = Σ(max_count per cluster) / total non-noise alerts.
        """
        if len(unique_clusters) == 0:
            return 0.0

        total_correct = 0
        total_points = 0

        for cid in unique_clusters:
            cluster_mask = pred == cid
            gt_in_cluster = gt[cluster_mask]
            counter = Counter(gt_in_cluster.tolist())
            max_count = counter.most_common(1)[0][1]
            total_correct += max_count
            total_points += len(gt_in_cluster)

        return total_correct / max(total_points, 1)

    @staticmethod
    def _root_cause_detection_rate(
        pred: np.ndarray,
        gt: np.ndarray,
        root_cause_indices: Optional[List[int]],
        predicted_root_cause_indices: Optional[List[int]],
    ) -> float:
        """Tỷ lệ phát hiện nguyên nhân gốc.

        Root cause alert được phát hiện đúng nếu:
        1. Nó nằm trong 1 cụm (không phải noise), VÀ
        2. Cụm đó chủ yếu gồm các alert cùng GT incident với root cause, VÀ
        3. Nó được liệt kê trong predicted_root_cause_indices (nếu có).

        A root cause alert is correctly detected if:
        1. It is in a cluster (not noise), AND
        2. That cluster predominantly contains alerts from the same GT incident, AND
        3. It is listed in predicted_root_cause_indices (if provided).
        """
        if root_cause_indices is None or len(root_cause_indices) == 0:
            return 0.0

        n_correct = 0
        n_total = len(root_cause_indices)

        for rc_idx in root_cause_indices:
            if rc_idx >= len(pred):
                continue

            # Kiểm tra không phải noise / Check not noise
            rc_cluster = pred[rc_idx]
            if rc_cluster < 0:
                continue

            # Kiểm tra cụm chủ yếu thuộc cùng GT incident / Check cluster dominance
            rc_gt_incident = gt[rc_idx]
            cluster_mask = pred == rc_cluster
            gt_in_cluster = gt[cluster_mask]
            counter = Counter(gt_in_cluster.tolist())
            dominant_incident = counter.most_common(1)[0][0]

            if dominant_incident != rc_gt_incident:
                continue

            # Kiểm tra predicted root causes nếu có / Check predicted root causes if provided
            if predicted_root_cause_indices is not None:
                if rc_idx not in predicted_root_cause_indices:
                    continue

            n_correct += 1

        return n_correct / max(n_total, 1)

    # -------------------------------------------------------------------------
    #  LLM Output Quality Metrics / Chỉ số chất lượng đầu ra LLM
    # -------------------------------------------------------------------------

    def evaluate_llm_output(
        self,
        incidents: List[Any],
        ground_truth: Dict[str, Any],
    ) -> LLMMetrics:
        """Đánh giá chất lượng đầu ra LLM / Evaluate LLM output quality.

        Args:
            incidents: Danh sách IncidentAnalysis từ LLM. Mỗi incident cần có:
                       - root_cause (str): nguyên nhân gốc LLM xác định
                       - priority (str): mức ưu tiên LLM gán (P1/P2/P3)
                       - summary (str): tóm tắt LLM tạo
                       - cluster_id (int): ID cụm
                       List of IncidentAnalysis from LLM.

            ground_truth: Dict chứa thông tin thực tế:
                          - "root_causes": Dict[cluster_id, str] - nguyên nhân gốc thực
                          - "priorities": Dict[cluster_id, str] - mức ưu tiên thực
                          - "alert_texts": Dict[cluster_id, List[str]] - text alert gốc trong cụm
                          Ground truth dictionary.

        Returns:
            LLMMetrics chứa tất cả chỉ số / containing all metrics.
        """
        if not incidents:
            logger.warning("No incidents to evaluate. / Không có incident để đánh giá.")
            return LLMMetrics()

        gt_root_causes = ground_truth.get("root_causes", {})
        gt_priorities = ground_truth.get("priorities", {})
        gt_alert_texts = ground_truth.get("alert_texts", {})

        n_incidents = len(incidents)
        root_cause_correct = 0
        priority_correct = 0
        hallucination_details: List[Dict[str, Any]] = []
        total_hallucinations = 0
        summary_lengths: List[int] = []
        actionability_scores: List[float] = []

        for incident in incidents:
            # Lấy thông tin từ incident / Extract incident info
            cluster_id = self._get_attr(incident, "cluster_id", None)
            llm_root_cause = self._get_attr(incident, "root_cause", "")
            llm_priority = self._get_attr(incident, "priority", "")
            llm_summary = self._get_attr(incident, "summary", "")

            cid_str = str(cluster_id)

            # 1. Root Cause Accuracy / Độ chính xác nguyên nhân gốc
            if cid_str in gt_root_causes or cluster_id in gt_root_causes:
                gt_rc = gt_root_causes.get(cid_str, gt_root_causes.get(cluster_id, ""))
                if self._root_cause_match(llm_root_cause, gt_rc):
                    root_cause_correct += 1

            # 2. Priority Accuracy / Độ chính xác mức ưu tiên
            if cid_str in gt_priorities or cluster_id in gt_priorities:
                gt_pri = gt_priorities.get(cid_str, gt_priorities.get(cluster_id, ""))
                if self._priority_match(llm_priority, gt_pri):
                    priority_correct += 1

            # 3. Hallucination Detection / Phát hiện ảo giác
            alert_texts = gt_alert_texts.get(cid_str, gt_alert_texts.get(cluster_id, []))
            hallucinated_items = self._detect_hallucinations(llm_summary, alert_texts)
            if hallucinated_items:
                total_hallucinations += 1
                hallucination_details.append({
                    "cluster_id": cluster_id,
                    "hallucinated_items": hallucinated_items,
                })

            # 4. Summary Length / Độ dài tóm tắt (approximate token count)
            token_count = len(llm_summary.split())
            summary_lengths.append(token_count)

            # 5. Actionability Score / Điểm khả thi hành động
            action_score = self._actionability_score(llm_summary)
            actionability_scores.append(action_score)

        metrics = LLMMetrics(
            root_cause_accuracy=root_cause_correct / max(n_incidents, 1),
            priority_accuracy=priority_correct / max(n_incidents, 1),
            hallucination_rate=total_hallucinations / max(n_incidents, 1),
            hallucination_details=hallucination_details,
            avg_summary_length=float(np.mean(summary_lengths)) if summary_lengths else 0.0,
            actionability_score=float(np.mean(actionability_scores)) if actionability_scores else 0.0,
            n_incidents_evaluated=n_incidents,
        )

        logger.info("LLM output evaluation complete. / Hoàn tất đánh giá đầu ra LLM.")
        logger.debug(metrics.summary_str())
        return metrics

    @staticmethod
    def _get_attr(obj: Any, name: str, default: Any) -> Any:
        """Lấy attribute từ object hoặc dict / Get attribute from object or dict."""
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    @staticmethod
    def _root_cause_match(predicted: str, ground_truth: str) -> bool:
        """So sánh root cause dự đoán với thực tế (fuzzy matching).

        Sử dụng so sánh chuỗi con: nếu GT chứa trong predicted hoặc ngược lại.
        Uses substring matching: if GT is contained in predicted or vice versa.
        Also checks for keyword overlap.
        """
        if not predicted or not ground_truth:
            return False

        pred_lower = predicted.lower().strip()
        gt_lower = ground_truth.lower().strip()

        # Exact match / So khớp chính xác
        if pred_lower == gt_lower:
            return True

        # Substring match / So khớp chuỗi con
        if gt_lower in pred_lower or pred_lower in gt_lower:
            return True

        # Keyword overlap / So khớp từ khóa
        pred_words = set(re.findall(r'\w+', pred_lower))
        gt_words = set(re.findall(r'\w+', gt_lower))
        # Loại bỏ stop words phổ biến / Remove common stop words
        stop_words = {"the", "a", "an", "is", "was", "are", "were", "in", "on", "at",
                      "to", "for", "of", "and", "or", "not", "with", "by", "from"}
        pred_words -= stop_words
        gt_words -= stop_words

        if not gt_words:
            return False

        overlap = len(pred_words & gt_words) / len(gt_words)
        return overlap >= 0.5

    @staticmethod
    def _priority_match(predicted: str, ground_truth: str) -> bool:
        """So sánh priority dự đoán với thực tế.

        Chuẩn hóa về P1/P2/P3 trước khi so sánh.
        Normalizes to P1/P2/P3 before comparison.
        """
        priority_aliases = {
            "p1": "P1", "critical": "P1", "high": "P1", "1": "P1",
            "p2": "P2", "warning": "P2", "medium": "P2", "2": "P2",
            "p3": "P3", "info": "P3", "low": "P3", "3": "P3", "informational": "P3",
        }

        def normalize(val: str) -> str:
            v = val.strip().lower()
            return priority_aliases.get(v, v.upper())

        return normalize(predicted) == normalize(ground_truth)

    @staticmethod
    def _detect_hallucinations(
        summary: str, input_alert_texts: List[str],
    ) -> List[str]:
        """Phát hiện ảo giác trong tóm tắt LLM.

        Kiểm tra xem LLM có đề cập IP, hostname, hoặc giá trị không có trong
        các alert đầu vào hay không.

        Check if LLM mentioned IPs, hostnames, or values NOT present in the input alerts.

        Returns:
            Danh sách các mục ảo giác / List of hallucinated items.
        """
        if not summary or not input_alert_texts:
            return []

        # Gộp tất cả text alert thành 1 chuỗi tham chiếu / Merge all alert texts
        reference_text = " ".join(input_alert_texts).lower()

        hallucinated: List[str] = []

        # Trích xuất IP addresses từ summary / Extract IPs from summary
        ip_pattern = r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
        summary_ips = set(re.findall(ip_pattern, summary))
        reference_ips = set(re.findall(ip_pattern, reference_text))
        for ip in summary_ips - reference_ips:
            hallucinated.append(f"IP: {ip}")

        # Trích xuất hostnames (patterns like host-xx, server-xx, router-xx)
        # Extract hostnames from summary
        hostname_pattern = r'\b(?:host|server|router|switch|node|container|pod|vm|service)[-_][\w.-]+\b'
        summary_hosts = set(h.lower() for h in re.findall(hostname_pattern, summary, re.IGNORECASE))
        reference_hosts = set(h.lower() for h in re.findall(hostname_pattern, reference_text, re.IGNORECASE))
        for host in summary_hosts - reference_hosts:
            hallucinated.append(f"Hostname: {host}")

        # Trích xuất giá trị số cụ thể (e.g., "99.5%", "150ms")
        # Extract specific numeric values
        numeric_pattern = r'\b\d+(?:\.\d+)?(?:%|ms|MB|GB|TB|Mbps|Gbps|s|sec|min|hours?)\b'
        summary_nums = set(n.lower() for n in re.findall(numeric_pattern, summary, re.IGNORECASE))
        reference_nums = set(n.lower() for n in re.findall(numeric_pattern, reference_text, re.IGNORECASE))
        for num in summary_nums - reference_nums:
            # Chỉ báo nếu giá trị "có vẻ cụ thể" / Only flag if value seems specific
            hallucinated.append(f"Value: {num}")

        return hallucinated

    @staticmethod
    def _actionability_score(summary: str) -> float:
        """Tính điểm hành động (heuristic) cho tóm tắt.

        Kiểm tra xem tóm tắt có chứa động từ hành động và đề xuất cụ thể không.
        Heuristic score: does the summary contain action verbs and specific recommendations?

        Returns:
            Điểm từ 0.0 đến 1.0 / Score from 0.0 to 1.0.
        """
        if not summary:
            return 0.0

        summary_lower = summary.lower()
        score = 0.0
        total_checks = 4

        # 1. Chứa từ khóa hành động / Contains action keywords (0-0.4 points)
        matching_actions = sum(
            1 for kw in ACTION_KEYWORDS if kw in summary_lower
        )
        action_ratio = min(matching_actions / 3.0, 1.0)  # ≥3 keywords = full score
        score += action_ratio * 0.4

        # 2. Chứa danh sách bước thực hiện / Contains numbered steps (0.2 points)
        step_pattern = r'(?:\d+[\.\)]\s|\-\s|\*\s|step\s+\d|bước\s+\d)'
        if re.search(step_pattern, summary_lower):
            score += 0.2

        # 3. Đề cập thành phần cụ thể / Mentions specific components (0.2 points)
        component_pattern = r'\b(?:server|service|node|container|interface|port|cpu|memory|disk|network|router|switch)\b'
        if re.search(component_pattern, summary_lower):
            score += 0.2

        # 4. Có phần "recommendation" hoặc "action" rõ ràng / Has explicit recommendation section (0.2 points)
        rec_pattern = r'(?:recommend|suggest|action|resolution|remediation|khuyến nghị|đề xuất|giải pháp|hành động)'
        if re.search(rec_pattern, summary_lower):
            score += 0.2

        return min(score, 1.0)

    # -------------------------------------------------------------------------
    #  System Comparison / So sánh hệ thống
    # -------------------------------------------------------------------------

    def compare_systems(
        self,
        system_a_results: Dict[str, Any],
        system_b_results: Dict[str, Any],
        system_a_name: str = "System A",
        system_b_name: str = "System B",
    ) -> ComparisonReport:
        """So sánh hai hệ thống và tạo báo cáo chi tiết.

        Compare two systems and generate a detailed comparison report
        with metric differences and statistical significance testing.

        Args:
            system_a_results: Kết quả hệ thống A, dict chứa:
                              - "clustering_metrics": ClusteringMetrics hoặc List[ClusteringMetrics]
                              - "llm_metrics": LLMMetrics (tùy chọn)
                              Results for system A.
            system_b_results: Kết quả hệ thống B (cùng cấu trúc).
                              Results for system B.
            system_a_name: Tên hiển thị hệ thống A.
            system_b_name: Tên hiển thị hệ thống B.

        Returns:
            ComparisonReport chứa chênh lệch, kiểm định thống kê, bảng LaTeX.
        """
        # Trích xuất giá trị trung bình các metrics / Extract average metrics
        a_metrics = self._extract_mean_metrics(system_a_results)
        b_metrics = self._extract_mean_metrics(system_b_results)

        # Tính chênh lệch / Compute differences (B - A)
        all_keys = sorted(set(a_metrics.keys()) | set(b_metrics.keys()))
        metric_diffs: Dict[str, float] = {}
        for k in all_keys:
            metric_diffs[k] = b_metrics.get(k, 0.0) - a_metrics.get(k, 0.0)

        # Kiểm định thống kê nếu có nhiều lần chạy / Statistical tests if multiple runs
        statistical_tests = self._run_statistical_tests(system_a_results, system_b_results)

        # Xác định hệ thống thắng / Determine winner
        winner = self._determine_winner(metric_diffs)

        # Tạo bảng LaTeX / Generate LaTeX table
        latex_table = self._generate_latex_table(
            a_metrics, b_metrics, metric_diffs, statistical_tests,
            system_a_name, system_b_name,
        )

        report = ComparisonReport(
            system_a_name=system_a_name,
            system_b_name=system_b_name,
            system_a_metrics=a_metrics,
            system_b_metrics=b_metrics,
            metric_diffs=metric_diffs,
            statistical_tests=statistical_tests,
            winner=winner,
            latex_table=latex_table,
        )

        logger.info(
            f"System comparison complete: {system_a_name} vs {system_b_name}. "
            f"Winner: {winner}. / Hoàn tất so sánh hệ thống."
        )
        return report

    @staticmethod
    def _extract_mean_metrics(results: Dict[str, Any]) -> Dict[str, float]:
        """Trích xuất giá trị trung bình từ kết quả / Extract mean metrics from results.

        Hỗ trợ cả single metrics và list of metrics (cho trung bình qua nhiều lần chạy).
        Supports both single metrics and lists of metrics (for averaging across runs).
        """
        metrics_dict: Dict[str, float] = {}
        clustering = results.get("clustering_metrics")

        if clustering is None:
            return metrics_dict

        if isinstance(clustering, list):
            # Nhiều lần chạy → lấy trung bình / Multiple runs → compute mean
            all_dicts = []
            for m in clustering:
                if isinstance(m, dict):
                    all_dicts.append(m)
                elif hasattr(m, "to_dict"):
                    all_dicts.append(m.to_dict())

            if all_dicts:
                for key in all_dicts[0]:
                    values = [d.get(key, 0.0) for d in all_dicts]
                    if all(isinstance(v, (int, float)) for v in values):
                        metrics_dict[key] = float(np.mean(values))
        else:
            if isinstance(clustering, dict):
                metrics_dict = {k: v for k, v in clustering.items()
                                if isinstance(v, (int, float))}
            elif hasattr(clustering, "to_dict"):
                d = clustering.to_dict()
                metrics_dict = {k: v for k, v in d.items()
                                if isinstance(v, (int, float))}

        # LLM metrics nếu có / LLM metrics if available
        llm = results.get("llm_metrics")
        if llm is not None:
            if isinstance(llm, dict):
                llm_dict = llm
            elif hasattr(llm, "to_dict"):
                llm_dict = llm.to_dict()
            else:
                llm_dict = {}

            for k, v in llm_dict.items():
                if isinstance(v, (int, float)):
                    metrics_dict[f"llm_{k}"] = float(v)

        return metrics_dict

    @staticmethod
    def _run_statistical_tests(
        results_a: Dict[str, Any],
        results_b: Dict[str, Any],
    ) -> Dict[str, Dict[str, float]]:
        """Chạy kiểm định thống kê giữa hai hệ thống.

        Sử dụng Wilcoxon signed-rank test (nếu ≥5 mẫu) hoặc paired t-test.
        Uses Wilcoxon signed-rank test (if ≥5 samples) or paired t-test.
        """
        statistical_results: Dict[str, Dict[str, float]] = {}

        clustering_a = results_a.get("clustering_metrics")
        clustering_b = results_b.get("clustering_metrics")

        if not isinstance(clustering_a, list) or not isinstance(clustering_b, list):
            return statistical_results

        if len(clustering_a) < 2 or len(clustering_b) < 2:
            return statistical_results

        # Chuyển thành dict lists / Convert to dict lists
        dicts_a = []
        dicts_b = []
        for m in clustering_a:
            dicts_a.append(m.to_dict() if hasattr(m, "to_dict") else m)
        for m in clustering_b:
            dicts_b.append(m.to_dict() if hasattr(m, "to_dict") else m)

        n = min(len(dicts_a), len(dicts_b))
        if n < 2:
            return statistical_results

        # Lấy các chỉ số số / Get numeric metrics
        numeric_keys = [k for k in dicts_a[0]
                        if isinstance(dicts_a[0].get(k), (int, float))]

        for key in numeric_keys:
            values_a = np.array([dicts_a[i].get(key, 0.0) for i in range(n)], dtype=float)
            values_b = np.array([dicts_b[i].get(key, 0.0) for i in range(n)], dtype=float)

            # Bỏ qua nếu giá trị giống nhau / Skip if values are identical
            if np.allclose(values_a, values_b):
                statistical_results[key] = {"statistic": 0.0, "p_value": 1.0, "test": "skip"}
                continue

            try:
                if n >= 5:
                    # Wilcoxon signed-rank test (non-parametric)
                    stat_val, p_val = stats.wilcoxon(values_a, values_b)
                    test_name = "wilcoxon"
                else:
                    # Paired t-test (parametric) cho mẫu nhỏ / for small samples
                    stat_val, p_val = stats.ttest_rel(values_a, values_b)
                    test_name = "paired_ttest"

                statistical_results[key] = {
                    "statistic": float(stat_val),
                    "p_value": float(p_val),
                    "test": test_name,
                }
            except Exception as e:
                logger.warning(f"Statistical test failed for {key}: {e}")
                statistical_results[key] = {"statistic": 0.0, "p_value": 1.0, "test": "error"}

        return statistical_results

    @staticmethod
    def _determine_winner(metric_diffs: Dict[str, float]) -> str:
        """Xác định hệ thống thắng dựa trên số chỉ số tốt hơn.

        Determine winner based on number of metrics where one system is better.
        Key metrics weighted higher: ARI, NMI, V-Measure, alert_reduction_rate.
        """
        key_metrics = {
            "adjusted_rand_index", "normalized_mutual_info", "v_measure",
            "alert_reduction_rate", "incident_recall", "incident_precision",
            "clustering_purity", "root_cause_detection_rate",
        }

        a_wins = 0
        b_wins = 0

        for metric, diff in metric_diffs.items():
            if metric in {"n_alerts", "n_clusters", "n_noise"}:
                continue  # Bỏ qua chỉ số đếm / Skip count metrics

            weight = 2.0 if metric in key_metrics else 1.0

            if diff > 0.001:
                b_wins += weight
            elif diff < -0.001:
                a_wins += weight

        if b_wins > a_wins * 1.1:
            return "B"
        elif a_wins > b_wins * 1.1:
            return "A"
        return "tie"

    @staticmethod
    def _generate_latex_table(
        a_metrics: Dict[str, float],
        b_metrics: Dict[str, float],
        diffs: Dict[str, float],
        stat_tests: Dict[str, Dict[str, float]],
        name_a: str,
        name_b: str,
    ) -> str:
        """Tạo bảng LaTeX cho báo cáo / Generate LaTeX table for the report.

        Returns:
            Chuỗi LaTeX bảng so sánh / LaTeX comparison table string.
        """
        # Chỉ hiện các chỉ số quan trọng / Show only key metrics
        display_metrics = [
            ("alert_reduction_rate", "Alert Reduction Rate (\\%)", True),
            ("adjusted_rand_index", "Adjusted Rand Index", True),
            ("normalized_mutual_info", "Normalized Mutual Information", True),
            ("v_measure", "V-Measure", True),
            ("clustering_purity", "Clustering Purity", True),
            ("incident_recall", "Incident Recall", True),
            ("incident_precision", "Incident Precision", True),
            ("root_cause_detection_rate", "Root Cause Detection Rate", True),
        ]

        lines = [
            r"\begin{table}[ht]",
            r"\centering",
            r"\caption{Comparison of clustering methods / So sánh phương pháp phân cụm}",
            r"\label{tab:comparison}",
            r"\begin{tabular}{lccc}",
            r"\hline",
            f"\\textbf{{Metric}} & \\textbf{{{name_a}}} & \\textbf{{{name_b}}} & \\textbf{{$\\Delta$}} \\\\",
            r"\hline",
        ]

        for key, label, higher_better in display_metrics:
            val_a = a_metrics.get(key, 0.0)
            val_b = b_metrics.get(key, 0.0)
            diff = diffs.get(key, 0.0)

            # Ký hiệu significance / Significance marker
            sig = ""
            if key in stat_tests:
                p_val = stat_tests[key].get("p_value", 1.0)
                if p_val < 0.001:
                    sig = "$^{***}$"
                elif p_val < 0.01:
                    sig = "$^{**}$"
                elif p_val < 0.05:
                    sig = "$^{*}$"

            # Bold winner / In đậm bên thắng
            is_percent = "%" in label
            fmt = ".2f" if is_percent else ".4f"
            a_str = f"{val_a:{fmt}}"
            b_str = f"{val_b:{fmt}}"

            if (higher_better and diff > 0.001) or (not higher_better and diff < -0.001):
                b_str = f"\\textbf{{{b_str}}}"
            elif (higher_better and diff < -0.001) or (not higher_better and diff > 0.001):
                a_str = f"\\textbf{{{a_str}}}"

            sign = "+" if diff >= 0 else ""
            diff_str = f"{sign}{diff:{fmt}}{sig}"

            lines.append(f"{label} & {a_str} & {b_str} & {diff_str} \\\\")

        lines.extend([
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
        ])

        return "\n".join(lines)

    # -------------------------------------------------------------------------
    #  Report Generation / Tạo báo cáo
    # -------------------------------------------------------------------------

    def generate_report(self, all_metrics: Dict[str, Any]) -> str:
        """Tạo báo cáo Markdown đầy đủ / Generate a full Markdown report.

        Args:
            all_metrics: Dict chứa tất cả kết quả đánh giá:
                         - "scenario_name": str
                         - "proposed": {"clustering_metrics": ..., "llm_metrics": ...}
                         - "baseline_rulebased": {"clustering_metrics": ...}
                         - "baseline_tfidf": {"clustering_metrics": ...}
                         - "comparison_proposed_vs_rulebased": ComparisonReport
                         - "comparison_proposed_vs_tfidf": ComparisonReport

        Returns:
            Chuỗi Markdown báo cáo đánh giá / Markdown evaluation report string.
        """
        scenario = all_metrics.get("scenario_name", "Unknown Scenario")

        sections: List[str] = []
        sections.append(f"# Evaluation Report / Báo cáo đánh giá")
        sections.append(f"## Scenario: {scenario}\n")

        # Proposed System / Hệ thống đề xuất
        proposed = all_metrics.get("proposed", {})
        if proposed:
            sections.append("## 1. Proposed System / Hệ thống đề xuất (HDBSCAN + LLM)\n")
            cm = proposed.get("clustering_metrics")
            if cm:
                sections.append("### Clustering Metrics / Chỉ số phân cụm\n")
                if hasattr(cm, "summary_str"):
                    sections.append(f"```\n{cm.summary_str()}\n```\n")
                else:
                    sections.append(f"```\n{json.dumps(cm, indent=2, default=str)}\n```\n")

            lm = proposed.get("llm_metrics")
            if lm:
                sections.append("### LLM Output Metrics / Chỉ số đầu ra LLM\n")
                if hasattr(lm, "summary_str"):
                    sections.append(f"```\n{lm.summary_str()}\n```\n")
                else:
                    sections.append(f"```\n{json.dumps(lm, indent=2, default=str)}\n```\n")

        # Baseline: Rule-based
        baseline_rb = all_metrics.get("baseline_rulebased", {})
        if baseline_rb:
            sections.append("## 2. Baseline: Rule-Based Clustering\n")
            cm = baseline_rb.get("clustering_metrics")
            if cm:
                sections.append("### Clustering Metrics / Chỉ số phân cụm\n")
                if hasattr(cm, "summary_str"):
                    sections.append(f"```\n{cm.summary_str()}\n```\n")
                else:
                    sections.append(f"```\n{json.dumps(cm, indent=2, default=str)}\n```\n")

        # Baseline: TF-IDF + DBSCAN
        baseline_tfidf = all_metrics.get("baseline_tfidf", {})
        if baseline_tfidf:
            sections.append("## 3. Baseline: TF-IDF + DBSCAN\n")
            cm = baseline_tfidf.get("clustering_metrics")
            if cm:
                sections.append("### Clustering Metrics / Chỉ số phân cụm\n")
                if hasattr(cm, "summary_str"):
                    sections.append(f"```\n{cm.summary_str()}\n```\n")
                else:
                    sections.append(f"```\n{json.dumps(cm, indent=2, default=str)}\n```\n")

        # Comparisons / So sánh
        for comp_key, title in [
            ("comparison_proposed_vs_rulebased", "Proposed vs Rule-Based"),
            ("comparison_proposed_vs_tfidf", "Proposed vs TF-IDF + DBSCAN"),
        ]:
            comp = all_metrics.get(comp_key)
            if comp:
                sections.append(f"## Comparison: {title}\n")
                if hasattr(comp, "summary_str"):
                    sections.append(f"```\n{comp.summary_str()}\n```\n")
                else:
                    sections.append(f"```\n{json.dumps(comp, indent=2, default=str)}\n```\n")

                if hasattr(comp, "latex_table") and comp.latex_table:
                    sections.append("### LaTeX Table\n")
                    sections.append(f"```latex\n{comp.latex_table}\n```\n")

        return "\n".join(sections)

    # -------------------------------------------------------------------------
    #  Visualization / Trực quan hóa
    # -------------------------------------------------------------------------

    def plot_results(
        self,
        all_metrics: Dict[str, Any],
        output_dir: Union[str, Path],
    ) -> List[str]:
        """Tạo biểu đồ matplotlib cho kết quả đánh giá.

        Generate matplotlib charts for evaluation results.
        Saves charts to the specified output directory.

        Args:
            all_metrics: Dict chứa tất cả kết quả đánh giá (same as generate_report).
            output_dir: Thư mục lưu biểu đồ / Output directory for charts.

        Returns:
            Danh sách đường dẫn file biểu đồ / List of chart file paths.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")  # Non-interactive backend
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning(
                "matplotlib not available, skipping plot generation. "
                "/ matplotlib không khả dụng, bỏ qua tạo biểu đồ."
            )
            return []

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        saved_files: List[str] = []

        # Thu thập metrics cho từng hệ thống / Collect metrics per system
        systems: Dict[str, Dict[str, float]] = {}
        for sys_key, sys_name in [
            ("proposed", "Proposed\n(HDBSCAN+LLM)"),
            ("baseline_rulebased", "Rule-Based"),
            ("baseline_tfidf", "TF-IDF\n+DBSCAN"),
        ]:
            sys_data = all_metrics.get(sys_key, {})
            cm = sys_data.get("clustering_metrics")
            if cm:
                if hasattr(cm, "to_dict"):
                    systems[sys_name] = cm.to_dict()
                elif isinstance(cm, dict):
                    systems[sys_name] = cm

        if not systems:
            logger.warning("No metrics to plot. / Không có chỉ số để vẽ biểu đồ.")
            return []

        # ---- Chart 1: Clustering Metrics Bar Chart / Biểu đồ cột chỉ số phân cụm ----
        key_metrics_for_bar = [
            ("adjusted_rand_index", "ARI"),
            ("normalized_mutual_info", "NMI"),
            ("v_measure", "V-Measure"),
            ("clustering_purity", "Purity"),
            ("incident_recall", "Inc. Recall"),
            ("incident_precision", "Inc. Precision"),
        ]

        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(key_metrics_for_bar))
        width = 0.8 / max(len(systems), 1)

        colors = ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"]
        for i, (sys_name, sys_metrics) in enumerate(systems.items()):
            values = [sys_metrics.get(key, 0.0) for key, _ in key_metrics_for_bar]
            offset = (i - len(systems) / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=sys_name, color=colors[i % len(colors)])
            # Hiển thị giá trị trên cột / Show values on bars
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8,
                )

        ax.set_ylabel("Score / Điểm")
        ax.set_title("Clustering Metrics Comparison / So sánh chỉ số phân cụm")
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in key_metrics_for_bar])
        ax.legend()
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        chart_path = str(output_path / "clustering_metrics_comparison.png")
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(chart_path)
        logger.info(f"Saved clustering metrics chart: {chart_path}")

        # ---- Chart 2: Alert Reduction Rate / Biểu đồ tỷ lệ giảm cảnh báo ----
        fig, ax = plt.subplots(figsize=(8, 5))
        sys_names = list(systems.keys())
        arr_values = [systems[n].get("alert_reduction_rate", 0.0) for n in sys_names]

        bars = ax.bar(sys_names, arr_values, color=colors[:len(sys_names)], edgecolor="black")
        for bar, val in zip(bars, arr_values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontweight="bold",
            )

        ax.set_ylabel("Alert Reduction Rate (%)")
        ax.set_title("Alert Reduction Rate Comparison / So sánh tỷ lệ giảm cảnh báo")
        ax.set_ylim(0, 110)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        chart_path = str(output_path / "alert_reduction_rate.png")
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(chart_path)
        logger.info(f"Saved alert reduction rate chart: {chart_path}")

        # ---- Chart 3: Radar/Spider Chart cho tổng quan / Overview radar chart ----
        radar_metrics = [
            ("adjusted_rand_index", "ARI"),
            ("normalized_mutual_info", "NMI"),
            ("v_measure", "V-Measure"),
            ("clustering_purity", "Purity"),
            ("incident_recall", "Recall"),
            ("incident_precision", "Precision"),
            ("root_cause_detection_rate", "Root Cause\nDetection"),
        ]

        n_metrics = len(radar_metrics)
        angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
        angles.append(angles[0])  # Đóng vòng / Close the loop

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

        for i, (sys_name, sys_metrics) in enumerate(systems.items()):
            values = [sys_metrics.get(key, 0.0) for key, _ in radar_metrics]
            values.append(values[0])  # Đóng vòng
            ax.plot(angles, values, "o-", linewidth=2, label=sys_name, color=colors[i % len(colors)])
            ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([label for _, label in radar_metrics], size=9)
        ax.set_ylim(0, 1.0)
        ax.set_title("System Comparison Radar / Biểu đồ radar so sánh hệ thống", pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
        plt.tight_layout()

        chart_path = str(output_path / "system_comparison_radar.png")
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(chart_path)
        logger.info(f"Saved radar chart: {chart_path}")

        # ---- Chart 4: LLM Metrics (nếu có) / LLM metrics chart (if available) ----
        proposed = all_metrics.get("proposed", {})
        lm = proposed.get("llm_metrics")
        if lm:
            lm_dict = lm.to_dict() if hasattr(lm, "to_dict") else lm

            fig, axes = plt.subplots(1, 3, figsize=(14, 5))

            # Root Cause & Priority Accuracy
            acc_labels = ["Root Cause\nAccuracy", "Priority\nAccuracy"]
            acc_values = [lm_dict.get("root_cause_accuracy", 0), lm_dict.get("priority_accuracy", 0)]
            axes[0].bar(acc_labels, acc_values, color=["#2196F3", "#4CAF50"], edgecolor="black")
            for j, v in enumerate(acc_values):
                axes[0].text(j, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
            axes[0].set_ylim(0, 1.15)
            axes[0].set_title("LLM Accuracy / Độ chính xác LLM")
            axes[0].grid(axis="y", alpha=0.3)

            # Hallucination Rate
            hall_val = lm_dict.get("hallucination_rate", 0)
            axes[1].bar(["Hallucination\nRate"], [hall_val], color="#F44336", edgecolor="black")
            axes[1].text(0, hall_val + 0.02, f"{hall_val:.2f}", ha="center", fontweight="bold")
            axes[1].set_ylim(0, max(1.0, hall_val + 0.2))
            axes[1].set_title("Hallucination Rate / Tỷ lệ ảo giác")
            axes[1].grid(axis="y", alpha=0.3)

            # Actionability Score
            action_val = lm_dict.get("actionability_score", 0)
            axes[2].bar(["Actionability\nScore"], [action_val], color="#FF9800", edgecolor="black")
            axes[2].text(0, action_val + 0.02, f"{action_val:.2f}", ha="center", fontweight="bold")
            axes[2].set_ylim(0, 1.15)
            axes[2].set_title("Actionability Score / Điểm hành động")
            axes[2].grid(axis="y", alpha=0.3)

            plt.suptitle("LLM Output Quality Metrics / Chỉ số chất lượng đầu ra LLM", fontsize=14)
            plt.tight_layout()

            chart_path = str(output_path / "llm_output_metrics.png")
            fig.savefig(chart_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved_files.append(chart_path)
            logger.info(f"Saved LLM metrics chart: {chart_path}")

        logger.info(
            f"Generated {len(saved_files)} charts in {output_dir}. "
            f"/ Đã tạo {len(saved_files)} biểu đồ."
        )
        return saved_files
