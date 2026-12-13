# -*- coding: utf-8 -*-
"""
Baseline Clustering Methods for AIOps Alert Clustering and Prioritization.
Các phương pháp phân cụm cơ sở cho hệ thống AIOps.

This module provides two baseline approaches for comparison against the primary
HDBSCAN + LLM pipeline:

1. RuleBasedClustering: Traditional NOC approach - groups alerts by instance
   within a time window with static priority mapping. No AI involved.

2. TFIDFClustering: ML-based approach - uses TF-IDF + DBSCAN/KMeans for
   clustering with statistical priority assignment. ML without LLM.

Both baselines share the same interface as TemporalClustering for easy
comparison in evaluation pipelines.

Author: Project B3 Team
"""

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_distances

logger = logging.getLogger(__name__)


# ======================================================================
# Baseline 1: Rule-Based Clustering
# Phân cụm dựa trên quy tắc - Phương pháp NOC truyền thống
# ======================================================================


class RuleBasedClustering:
    """Traditional rule-based alert grouping (NOC approach without AI).

    Groups alerts by the same ``instance`` field within a configurable
    time window. Priority is assigned via a static severity mapping.
    Summaries use simple template-based string concatenation.

    This baseline represents how a traditional Network Operations Center
    would manually group and prioritize alerts without any AI assistance.

    Attributes:
        time_window_seconds: Maximum seconds between alerts to group together.
        severity_priority_map: Maps severity labels to priority levels.
        labels_: Cluster labels assigned after fit().
        n_clusters_: Number of clusters found.
    """

    # Static severity → priority mapping / Ánh xạ mức nghiêm trọng → ưu tiên
    DEFAULT_SEVERITY_MAP: Dict[str, str] = {
        "critical": "P1",
        "error": "P1",
        "warning": "P2",
        "info": "P3",
        "informational": "P3",
        "none": "P3",
    }

    def __init__(
        self,
        time_window_seconds: float = 300.0,
        severity_priority_map: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize RuleBasedClustering.

        Args:
            time_window_seconds: Time window in seconds for grouping alerts
                from the same instance. Default 300s (5 minutes).
            severity_priority_map: Custom severity → priority mapping.
                If None, uses DEFAULT_SEVERITY_MAP.
        """
        self.time_window_seconds = time_window_seconds
        self.severity_priority_map = (
            severity_priority_map
            if severity_priority_map is not None
            else self.DEFAULT_SEVERITY_MAP.copy()
        )

        # Populated after fit() / Được điền sau khi fit()
        self.labels_: Optional[np.ndarray] = None
        self.n_clusters_: int = 0
        self._metadata: Optional[pd.DataFrame] = None
        self._clusters: Optional[Dict[int, List[int]]] = None

    def fit(
        self,
        distance_matrix: Optional[np.ndarray] = None,
        metadata: Optional[pd.DataFrame] = None,
    ) -> "RuleBasedClustering":
        """Group alerts by instance within the time window.

        Unlike HDBSCAN, this method ignores the distance matrix and works
        directly from the metadata DataFrame.
        Khác với HDBSCAN, phương pháp này bỏ qua ma trận khoảng cách
        và làm việc trực tiếp từ DataFrame metadata.

        Args:
            distance_matrix: Ignored. Accepted for interface compatibility.
            metadata: DataFrame with at least 'instance' and a timestamp column
                (parsed_timestamp, starts_at, or timestamp).

        Returns:
            self, for method chaining.

        Raises:
            ValueError: If metadata is None or missing required columns.
        """
        if metadata is None or metadata.empty:
            raise ValueError(
                "RuleBasedClustering requires metadata DataFrame with "
                "'instance' and timestamp columns."
            )

        self._metadata = metadata.copy()
        n = len(metadata)

        # Identify instance column / Xác định cột instance
        if "instance" not in metadata.columns:
            logger.warning(
                "No 'instance' column found. Grouping all alerts into one cluster."
            )
            self.labels_ = np.zeros(n, dtype=int)
            self.n_clusters_ = 1
            self._build_cluster_dict()
            return self

        # Identify timestamp column / Xác định cột timestamp
        ts_col = None
        for candidate in ["parsed_timestamp", "starts_at", "timestamp", "startsAt"]:
            if candidate in metadata.columns:
                ts_col = candidate
                break

        if ts_col is None:
            logger.warning(
                "No timestamp column found. Grouping by instance only (no time window)."
            )
            # Group by instance only / Phân nhóm chỉ theo instance
            instances = metadata["instance"].fillna("unknown").astype(str)
            unique_instances = instances.unique()
            instance_to_cluster = {
                inst: idx for idx, inst in enumerate(unique_instances)
            }
            self.labels_ = np.array(
                [instance_to_cluster[inst] for inst in instances], dtype=int
            )
            self.n_clusters_ = len(unique_instances)
            self._build_cluster_dict()
            return self

        # Parse timestamps / Phân tích timestamp
        timestamps = pd.to_datetime(metadata[ts_col], errors="coerce", utc=True)
        instances = metadata["instance"].fillna("unknown").astype(str)

        # Sort by instance then timestamp for grouping
        # Sắp xếp theo instance rồi timestamp để phân nhóm
        df_sorted = pd.DataFrame(
            {
                "original_idx": range(n),
                "instance": instances.values,
                "timestamp": timestamps.values,
            }
        ).sort_values(["instance", "timestamp"])

        labels = np.full(n, -1, dtype=int)
        current_cluster = 0

        # Group by instance / Phân nhóm theo instance
        for instance_name, group in df_sorted.groupby("instance"):
            group_sorted = group.sort_values("timestamp")
            indices = group_sorted["original_idx"].values
            ts_values = group_sorted["timestamp"].values

            # Start a new cluster for each instance group
            cluster_start_idx = 0
            labels[indices[0]] = current_cluster

            for i in range(1, len(indices)):
                ts_current = pd.Timestamp(ts_values[i])
                ts_prev = pd.Timestamp(ts_values[i - 1])

                # Check if both are valid timestamps
                if pd.isna(ts_current) or pd.isna(ts_prev):
                    labels[indices[i]] = current_cluster
                    continue

                time_diff = abs((ts_current - ts_prev).total_seconds())

                if time_diff <= self.time_window_seconds:
                    # Same cluster / Cùng cụm
                    labels[indices[i]] = current_cluster
                else:
                    # New cluster: time gap exceeds window
                    # Cụm mới: khoảng cách thời gian vượt quá cửa sổ
                    current_cluster += 1
                    labels[indices[i]] = current_cluster

            current_cluster += 1

        self.labels_ = labels
        self.n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
        self._build_cluster_dict()

        logger.info(
            "RuleBasedClustering: %d clusters from %d alerts "
            "(time_window=%.0fs).",
            self.n_clusters_,
            n,
            self.time_window_seconds,
        )
        return self

    def _build_cluster_dict(self) -> None:
        """Build the cluster_id → member_indices mapping."""
        self._clusters = {}
        if self.labels_ is not None:
            for idx, label in enumerate(self.labels_):
                label_int = int(label)
                if label_int not in self._clusters:
                    self._clusters[label_int] = []
                self._clusters[label_int].append(idx)

    def get_clusters(self) -> Dict[int, List[int]]:
        """Get cluster assignments as a dictionary.

        Returns:
            Dictionary mapping cluster_id → list of alert indices.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self._clusters is None:
            raise RuntimeError("Must call fit() before get_clusters().")
        return self._clusters

    def get_cluster_summary(
        self, cluster_id: int
    ) -> Dict[str, Any]:
        """Generate a rule-based summary for a cluster.

        Uses template-based concatenation and static severity mapping.
        Sử dụng ghép nối theo mẫu và ánh xạ mức nghiêm trọng tĩnh.

        Args:
            cluster_id: The cluster ID to summarize.

        Returns:
            Dictionary with:
                - cluster_id, size, member_indices
                - priority: P1/P2/P3 based on highest severity in cluster
                - dominant_severity
                - severity_distribution
                - summary_text: template-based description
                - time_span_seconds (if timestamps available)

        Raises:
            RuntimeError: If fit() has not been called.
            ValueError: If cluster_id does not exist.
        """
        if self._clusters is None:
            raise RuntimeError("Must call fit() before get_cluster_summary().")

        if cluster_id not in self._clusters:
            raise ValueError(
                f"Cluster {cluster_id} not found. "
                f"Available clusters: {sorted(self._clusters.keys())}"
            )

        member_indices = self._clusters[cluster_id]
        size = len(member_indices)

        summary: Dict[str, Any] = {
            "cluster_id": cluster_id,
            "size": size,
            "member_indices": member_indices,
        }

        if self._metadata is not None:
            members = self._metadata.iloc[member_indices]

            # Severity distribution / Phân bố mức nghiêm trọng
            if "severity" in members.columns:
                sev = members["severity"].fillna("unknown").str.lower()
                sev_counts = sev.value_counts().to_dict()
                summary["severity_distribution"] = sev_counts
                summary["dominant_severity"] = sev.mode().iloc[0] if not sev.empty else "unknown"

                # Priority: use highest severity in the cluster
                # Ưu tiên: dùng mức nghiêm trọng cao nhất trong cụm
                priority_order = ["P1", "P2", "P3"]
                assigned_priorities = [
                    self.severity_priority_map.get(s, "P3") for s in sev
                ]
                summary["priority"] = min(
                    assigned_priorities,
                    key=lambda p: priority_order.index(p)
                    if p in priority_order
                    else 99,
                )
            else:
                summary["severity_distribution"] = {}
                summary["dominant_severity"] = "unknown"
                summary["priority"] = "P3"

            # Time span / Khoảng thời gian
            ts_col = None
            for candidate in ["parsed_timestamp", "starts_at", "timestamp"]:
                if candidate in members.columns:
                    ts_col = candidate
                    break
            if ts_col is not None:
                ts = pd.to_datetime(members[ts_col], errors="coerce")
                ts_valid = ts.dropna()
                if len(ts_valid) >= 2:
                    summary["time_span_seconds"] = float(
                        (ts_valid.max() - ts_valid.min()).total_seconds()
                    )
                else:
                    summary["time_span_seconds"] = 0.0
            else:
                summary["time_span_seconds"] = None

            # Template-based summary text / Văn bản tóm tắt theo mẫu
            instance_name = (
                members["instance"].iloc[0]
                if "instance" in members.columns
                else "unknown"
            )
            alert_names = (
                members["alert_name"].unique().tolist()
                if "alert_name" in members.columns
                else []
            )
            summary["summary_text"] = (
                f"Cluster {cluster_id}: {size} alerts on instance "
                f"'{instance_name}'. Alert types: {', '.join(str(a) for a in alert_names[:5])}. "
                f"Priority: {summary.get('priority', 'P3')}."
            )
            summary["representative_index"] = member_indices[0]
        else:
            summary["severity_distribution"] = {}
            summary["dominant_severity"] = "unknown"
            summary["priority"] = "P3"
            summary["summary_text"] = f"Cluster {cluster_id}: {size} alerts."
            summary["representative_index"] = member_indices[0] if member_indices else None
            summary["time_span_seconds"] = None

        return summary

    def get_all_cluster_summaries(self) -> List[Dict[str, Any]]:
        """Get summaries for all clusters.

        Returns:
            List of cluster summary dictionaries sorted by cluster_id.
        """
        clusters = self.get_clusters()
        return [
            self.get_cluster_summary(cid)
            for cid in sorted(clusters.keys())
            if cid != -1
        ]


# ======================================================================
# Baseline 2: TF-IDF + DBSCAN/KMeans Clustering
# Phân cụm TF-IDF + DBSCAN/KMeans - ML không dùng LLM
# ======================================================================


class TFIDFClustering:
    """ML-based clustering using TF-IDF vectors and DBSCAN or KMeans.

    This baseline represents "ML without LLM" — it uses TF-IDF for feature
    extraction and either DBSCAN or KMeans for clustering. Priority is
    assigned based on cluster statistics (percentage of critical alerts and
    cluster size). Summaries are extractive (pick the most representative
    alert description).

    Attributes:
        method: Clustering algorithm to use ('dbscan' or 'kmeans').
        n_clusters: Number of clusters for KMeans (ignored for DBSCAN).
        dbscan_eps: DBSCAN epsilon parameter.
        dbscan_min_samples: DBSCAN min_samples parameter.
        tfidf_max_features: Maximum features for TF-IDF.
        labels_: Cluster labels assigned after fit().
        n_clusters_: Actual number of clusters found.
    """

    def __init__(
        self,
        method: str = "dbscan",
        n_clusters: int = 10,
        dbscan_eps: float = 0.5,
        dbscan_min_samples: int = 3,
        tfidf_max_features: int = 5000,
        tfidf_ngram_range: Tuple[int, int] = (1, 2),
    ) -> None:
        """Initialize TFIDFClustering.

        Args:
            method: 'dbscan' or 'kmeans'. Determines the clustering algorithm.
            n_clusters: Number of clusters for KMeans. Ignored for DBSCAN.
            dbscan_eps: Epsilon neighborhood radius for DBSCAN.
            dbscan_min_samples: Minimum samples for DBSCAN core points.
            tfidf_max_features: Maximum number of TF-IDF features.
            tfidf_ngram_range: N-gram range for TF-IDF.
        """
        valid_methods = {"dbscan", "kmeans"}
        if method not in valid_methods:
            raise ValueError(
                f"method must be one of {valid_methods}, got '{method}'"
            )

        self.method = method
        self.n_clusters_param = n_clusters
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.tfidf_max_features = tfidf_max_features
        self.tfidf_ngram_range = tfidf_ngram_range

        # Populated after fit() / Được điền sau khi fit()
        self.labels_: Optional[np.ndarray] = None
        self.n_clusters_: int = 0
        self._metadata: Optional[pd.DataFrame] = None
        self._clusters: Optional[Dict[int, List[int]]] = None
        self._tfidf_matrix: Optional[np.ndarray] = None
        self._tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self._texts: Optional[List[str]] = None

    def fit(
        self,
        distance_matrix: Optional[np.ndarray] = None,
        metadata: Optional[pd.DataFrame] = None,
        texts: Optional[List[str]] = None,
    ) -> "TFIDFClustering":
        """Fit TF-IDF clustering on alert texts.

        This method accepts either pre-extracted texts or builds them from
        the metadata DataFrame. The distance_matrix parameter is ignored
        (accepted for interface compatibility).

        Args:
            distance_matrix: Ignored. Accepted for interface compatibility.
            metadata: DataFrame with alert details. If texts is None,
                the 'rich_text' or 'description' column is used.
            texts: Optional list of cleaned text strings to cluster.
                If provided, these are used directly for TF-IDF.

        Returns:
            self, for method chaining.

        Raises:
            ValueError: If no texts can be extracted.
        """
        self._metadata = metadata

        # Extract texts / Trích xuất văn bản
        if texts is not None:
            self._texts = texts
        elif metadata is not None:
            text_col = None
            for candidate in ["rich_text", "description", "alert_name"]:
                if candidate in metadata.columns:
                    text_col = candidate
                    break
            if text_col is None:
                raise ValueError(
                    "No suitable text column found in metadata. "
                    "Provide texts explicitly or ensure metadata has "
                    "'rich_text', 'description', or 'alert_name'."
                )
            self._texts = (
                metadata[text_col].fillna("").astype(str).tolist()
            )
        else:
            raise ValueError(
                "Either texts or metadata must be provided for TFIDFClustering."
            )

        n = len(self._texts)
        if n == 0:
            raise ValueError("No texts to cluster.")

        logger.info(
            "Fitting TFIDFClustering (method=%s) on %d texts...",
            self.method,
            n,
        )

        # Compute TF-IDF matrix / Tính ma trận TF-IDF
        self._tfidf_vectorizer = TfidfVectorizer(
            max_features=self.tfidf_max_features,
            ngram_range=self.tfidf_ngram_range,
            stop_words="english",
            sublinear_tf=True,
            dtype=np.float32,
        )
        tfidf_sparse = self._tfidf_vectorizer.fit_transform(self._texts)
        self._tfidf_matrix = tfidf_sparse.toarray()

        logger.info(
            "TF-IDF matrix: shape=%s, vocab_size=%d",
            self._tfidf_matrix.shape,
            len(self._tfidf_vectorizer.vocabulary_),
        )

        # Cluster / Phân cụm
        if self.method == "dbscan":
            self._fit_dbscan()
        else:
            self._fit_kmeans(n)

        self._build_cluster_dict()

        logger.info(
            "TFIDFClustering found %d clusters from %d alerts.",
            self.n_clusters_,
            n,
        )
        return self

    def _fit_dbscan(self) -> None:
        """Run DBSCAN on cosine distance matrix derived from TF-IDF vectors."""
        cosine_dist = cosine_distances(self._tfidf_matrix)

        clusterer = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.dbscan_min_samples,
            metric="precomputed",
        )
        self.labels_ = clusterer.fit_predict(cosine_dist)
        self.n_clusters_ = len(set(self.labels_)) - (
            1 if -1 in self.labels_ else 0
        )

        # If DBSCAN produces too many noise points, fall back to KMeans
        # Nếu DBSCAN tạo quá nhiều điểm nhiễu, chuyển sang KMeans
        noise_ratio = float(np.sum(self.labels_ == -1)) / len(self.labels_)
        if noise_ratio > 0.8:
            logger.warning(
                "DBSCAN produced %.1f%% noise. Falling back to KMeans.",
                noise_ratio * 100,
            )
            self._fit_kmeans(len(self.labels_))

    def _fit_kmeans(self, n: int) -> None:
        """Run KMeans on TF-IDF vectors."""
        actual_k = min(self.n_clusters_param, n)
        if actual_k < 2:
            actual_k = 1

        kmeans = KMeans(
            n_clusters=actual_k,
            random_state=42,
            n_init=10,
            max_iter=300,
        )
        self.labels_ = kmeans.fit_predict(self._tfidf_matrix)
        self.n_clusters_ = actual_k

    def _build_cluster_dict(self) -> None:
        """Build the cluster_id → member_indices mapping."""
        self._clusters = {}
        if self.labels_ is not None:
            for idx, label in enumerate(self.labels_):
                label_int = int(label)
                if label_int not in self._clusters:
                    self._clusters[label_int] = []
                self._clusters[label_int].append(idx)

    def get_clusters(self) -> Dict[int, List[int]]:
        """Get cluster assignments as a dictionary.

        Returns:
            Dictionary mapping cluster_id → list of alert indices.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self._clusters is None:
            raise RuntimeError("Must call fit() before get_clusters().")
        return self._clusters

    def get_cluster_summary(
        self, cluster_id: int
    ) -> Dict[str, Any]:
        """Generate a summary for a cluster using extractive approach.

        Priority is computed from cluster statistics:
            - P1: ≥50% critical/error alerts or cluster size ≥ 20
            - P2: ≥30% warning alerts or cluster size ≥ 10
            - P3: all other clusters

        Summary text is the description of the most representative alert
        (closest to the cluster centroid in TF-IDF space).
        Ưu tiên dựa trên thống kê cụm. Tóm tắt là mô tả cảnh báo đại diện nhất.

        Args:
            cluster_id: The cluster ID to summarize.

        Returns:
            Dictionary with cluster statistics and extractive summary.

        Raises:
            RuntimeError: If fit() has not been called.
            ValueError: If cluster_id does not exist.
        """
        if self._clusters is None:
            raise RuntimeError("Must call fit() before get_cluster_summary().")

        if cluster_id not in self._clusters:
            raise ValueError(
                f"Cluster {cluster_id} not found. "
                f"Available clusters: {sorted(self._clusters.keys())}"
            )

        member_indices = self._clusters[cluster_id]
        size = len(member_indices)

        summary: Dict[str, Any] = {
            "cluster_id": cluster_id,
            "size": size,
            "member_indices": member_indices,
        }

        # Find representative alert (closest to centroid in TF-IDF space)
        # Tìm cảnh báo đại diện (gần trọng tâm nhất trong không gian TF-IDF)
        if self._tfidf_matrix is not None and size > 0:
            member_vectors = self._tfidf_matrix[member_indices]
            centroid = member_vectors.mean(axis=0, keepdims=True)
            dists_to_centroid = cosine_distances(member_vectors, centroid).ravel()
            rep_local_idx = int(np.argmin(dists_to_centroid))
            rep_global_idx = member_indices[rep_local_idx]
            summary["representative_index"] = rep_global_idx
        else:
            summary["representative_index"] = (
                member_indices[0] if member_indices else None
            )

        # Severity distribution and priority / Phân bố mức nghiêm trọng và ưu tiên
        if self._metadata is not None and "severity" in self._metadata.columns:
            severities = (
                self._metadata.iloc[member_indices]["severity"]
                .fillna("unknown")
                .str.lower()
            )
            sev_counts = severities.value_counts().to_dict()
            summary["severity_distribution"] = sev_counts
            summary["dominant_severity"] = (
                severities.mode().iloc[0] if not severities.empty else "unknown"
            )

            # Statistical priority assignment
            # Gán ưu tiên dựa trên thống kê
            total = len(severities)
            critical_pct = (
                sev_counts.get("critical", 0) + sev_counts.get("error", 0)
            ) / max(total, 1)
            warning_pct = sev_counts.get("warning", 0) / max(total, 1)

            if critical_pct >= 0.5 or size >= 20:
                summary["priority"] = "P1"
            elif warning_pct >= 0.3 or size >= 10:
                summary["priority"] = "P2"
            else:
                summary["priority"] = "P3"
        else:
            summary["severity_distribution"] = {}
            summary["dominant_severity"] = "unknown"
            # Priority based on cluster size only / Ưu tiên chỉ dựa trên kích thước
            if size >= 20:
                summary["priority"] = "P1"
            elif size >= 10:
                summary["priority"] = "P2"
            else:
                summary["priority"] = "P3"

        # Extractive summary: use the representative alert's text
        # Tóm tắt trích xuất: dùng văn bản của cảnh báo đại diện
        rep_idx = summary.get("representative_index")
        if rep_idx is not None and self._metadata is not None:
            desc_col = None
            for candidate in ["description", "rich_text", "alert_name"]:
                if candidate in self._metadata.columns:
                    desc_col = candidate
                    break
            if desc_col is not None:
                rep_text = str(self._metadata.iloc[rep_idx][desc_col])
                summary["summary_text"] = (
                    f"[{summary.get('priority', 'P3')}] "
                    f"Cluster of {size} alerts. "
                    f"Representative: {rep_text[:300]}"
                )
            else:
                summary["summary_text"] = (
                    f"[{summary.get('priority', 'P3')}] "
                    f"Cluster of {size} alerts."
                )
        elif rep_idx is not None and self._texts is not None:
            summary["summary_text"] = (
                f"[{summary.get('priority', 'P3')}] "
                f"Cluster of {size} alerts. "
                f"Representative: {self._texts[rep_idx][:300]}"
            )
        else:
            summary["summary_text"] = (
                f"[{summary.get('priority', 'P3')}] Cluster of {size} alerts."
            )

        # Time span / Khoảng thời gian
        if self._metadata is not None:
            ts_col = None
            for candidate in ["parsed_timestamp", "starts_at", "timestamp"]:
                if candidate in self._metadata.columns:
                    ts_col = candidate
                    break
            if ts_col is not None:
                ts = pd.to_datetime(
                    self._metadata.iloc[member_indices][ts_col],
                    errors="coerce",
                )
                ts_valid = ts.dropna()
                if len(ts_valid) >= 2:
                    summary["time_span_seconds"] = float(
                        (ts_valid.max() - ts_valid.min()).total_seconds()
                    )
                else:
                    summary["time_span_seconds"] = 0.0
            else:
                summary["time_span_seconds"] = None
        else:
            summary["time_span_seconds"] = None

        return summary

    def get_all_cluster_summaries(self) -> List[Dict[str, Any]]:
        """Get summaries for all clusters (excluding noise cluster -1).

        Returns:
            List of cluster summary dictionaries sorted by cluster_id.
        """
        clusters = self.get_clusters()
        return [
            self.get_cluster_summary(cid)
            for cid in sorted(clusters.keys())
            if cid != -1
        ]
