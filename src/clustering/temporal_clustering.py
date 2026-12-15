# -*- coding: utf-8 -*-
"""
Temporal Clustering using HDBSCAN for AIOps Alert Clustering and Prioritization.
Phân cụm thời gian sử dụng HDBSCAN cho hệ thống AIOps.

This module applies HDBSCAN on a precomputed distance matrix (combined semantic
and temporal distances) to discover alert clusters. It also handles noise point
reassignment and computes per-cluster statistics.

Author: Project B3 Team
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import hdbscan
    _HDBSCAN_IMPL = "hdbscan"
    _HDBSCAN_AVAILABLE = True
except ImportError:
    try:
        from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
        _HDBSCAN_IMPL = "sklearn"
        _HDBSCAN_AVAILABLE = True
    except ImportError:
        _HDBSCAN_IMPL = None
        _HDBSCAN_AVAILABLE = False

from sklearn.metrics import pairwise_distances

logger = logging.getLogger(__name__)


class TemporalClustering:
    """HDBSCAN-based clustering on precomputed distance matrices.

    This is the primary clustering approach for the AIOps system. It uses
    HDBSCAN with a precomputed distance matrix that blends semantic similarity
    and temporal proximity, enabling the discovery of alert clusters that are
    both semantically related and temporally co-occurring.

    Attributes:
        min_cluster_size: Minimum number of alerts to form a cluster.
        min_samples: HDBSCAN min_samples parameter (controls density).
        noise_reassign_threshold: Max distance to reassign a noise point
            to the nearest cluster centroid.
        labels_: Cluster labels assigned after fit() (-1 = noise).
        probabilities_: HDBSCAN membership probabilities.
        n_clusters_: Number of clusters found (excluding noise).
    """

    def __init__(
        self,
        min_cluster_size: int = 5,
        min_samples: int = 3,
        noise_reassign_threshold: float = 0.5,
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: str = "eom",
    ) -> None:
        """Initialize TemporalClustering.

        Args:
            min_cluster_size: Minimum cluster size for HDBSCAN.
                Smaller values find more (possibly noisier) clusters.
            min_samples: Controls how conservative clustering is.
                Higher values → more points classified as noise.
            noise_reassign_threshold: Maximum distance for reassigning noise
                points to their nearest cluster. Set to 0.0 to disable.
            cluster_selection_epsilon: HDBSCAN epsilon for cluster merging.
            cluster_selection_method: 'eom' (Excess of Mass) or 'leaf'.
        """
        if not _HDBSCAN_AVAILABLE:
            raise ImportError(
                "hdbscan is required for TemporalClustering. "
                "Install with: pip install hdbscan"
            )

        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.noise_reassign_threshold = noise_reassign_threshold
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.cluster_selection_method = cluster_selection_method

        # Populated after fit() / Được điền sau khi fit()
        self.labels_: Optional[np.ndarray] = None
        self.probabilities_: Optional[np.ndarray] = None
        self.n_clusters_: int = 0
        self._distance_matrix: Optional[np.ndarray] = None
        self._clusterer: Optional[hdbscan.HDBSCAN] = None
        self._metadata: Optional[pd.DataFrame] = None

    def fit(
        self,
        distance_matrix: np.ndarray,
        metadata: Optional[pd.DataFrame] = None,
    ) -> "TemporalClustering":
        """Fit HDBSCAN on a precomputed distance matrix.

        Args:
            distance_matrix: Symmetric 2D numpy array of shape (n, n) with
                pairwise distances. Must be non-negative with zero diagonal.
            metadata: Optional DataFrame with alert details (same index order
                as the distance matrix). Used for cluster summaries.

        Returns:
            self, for method chaining.

        Raises:
            ValueError: If the distance matrix is invalid.
        """
        self._validate_distance_matrix(distance_matrix)
        self._distance_matrix = distance_matrix
        self._metadata = metadata
        n = len(distance_matrix)

        logger.info(
            "Fitting HDBSCAN on %d alerts (min_cluster_size=%d, min_samples=%d)...",
            n,
            self.min_cluster_size,
            self.min_samples,
        )

        # Handle edge cases / Xử lý các trường hợp đặc biệt
        if n < self.min_cluster_size:
            logger.warning(
                "Number of alerts (%d) < min_cluster_size (%d). "
                "All points assigned to cluster 0.",
                n,
                self.min_cluster_size,
            )
            self.labels_ = np.zeros(n, dtype=int)
            self.probabilities_ = np.ones(n, dtype=float)
            self.n_clusters_ = 1
            return self

        # Run HDBSCAN / Chạy HDBSCAN
        if _HDBSCAN_IMPL == "hdbscan":
            self._clusterer = hdbscan.HDBSCAN(
                min_cluster_size=self.min_cluster_size,
                min_samples=self.min_samples,
                metric="precomputed",
                cluster_selection_epsilon=self.cluster_selection_epsilon,
                cluster_selection_method=self.cluster_selection_method,
            )
        else:
            self._clusterer = SklearnHDBSCAN(
                min_cluster_size=self.min_cluster_size,
                min_samples=self.min_samples,
                metric="precomputed",
                cluster_selection_epsilon=self.cluster_selection_epsilon,
                cluster_selection_method=self.cluster_selection_method,
            )
        self._clusterer.fit(distance_matrix)

        self.labels_ = self._clusterer.labels_.copy()
        self.probabilities_ = self._clusterer.probabilities_.copy()

        noise_count = int(np.sum(self.labels_ == -1))
        self.n_clusters_ = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)

        logger.info(
            "HDBSCAN found %d clusters and %d noise points.",
            self.n_clusters_,
            noise_count,
        )

        # Post-process: reassign noise points / Hậu xử lý: gán lại điểm nhiễu
        if self.noise_reassign_threshold > 0 and noise_count > 0:
            self.assign_noise_points(
                distance_matrix, threshold=self.noise_reassign_threshold
            )

        return self

    def assign_noise_points(
        self,
        distance_matrix: np.ndarray,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Reassign noise points to the nearest cluster if within threshold.

        For each noise point (label == -1), find the nearest non-noise point
        and assign the noise point to the same cluster if the distance is
        below the threshold. This reduces noise at the cost of potentially
        less pure clusters.
        Gán lại các điểm nhiễu vào cụm gần nhất nếu nằm trong ngưỡng.

        Args:
            distance_matrix: Precomputed distance matrix of shape (n, n).
            threshold: Maximum distance to allow reassignment.

        Returns:
            Updated labels array.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self.labels_ is None:
            raise RuntimeError("Must call fit() before assign_noise_points().")

        noise_mask = self.labels_ == -1
        noise_indices = np.where(noise_mask)[0]
        cluster_indices = np.where(~noise_mask)[0]

        if len(noise_indices) == 0 or len(cluster_indices) == 0:
            logger.info("No noise points or no clusters to reassign to.")
            return self.labels_

        reassigned = 0
        for ni in noise_indices:
            # Distances from noise point to all clustered points
            # Khoảng cách từ điểm nhiễu đến tất cả điểm đã phân cụm
            dists = distance_matrix[ni, cluster_indices]
            nearest_idx = cluster_indices[np.argmin(dists)]
            min_dist = dists.min()

            if min_dist <= threshold:
                self.labels_[ni] = self.labels_[nearest_idx]
                # Assign a low probability since this is a reassignment
                if self.probabilities_ is not None:
                    self.probabilities_[ni] = max(0.1, 1.0 - min_dist)
                reassigned += 1

        remaining_noise = int(np.sum(self.labels_ == -1))
        self.n_clusters_ = len(set(self.labels_)) - (
            1 if -1 in self.labels_ else 0
        )

        logger.info(
            "Noise reassignment: %d of %d noise points reassigned "
            "(threshold=%.3f). %d still noise.",
            reassigned,
            len(noise_indices),
            threshold,
            remaining_noise,
        )
        return self.labels_

    def get_clusters(self) -> Dict[int, List[int]]:
        """Get cluster assignments as a dictionary.

        Returns:
            Dictionary mapping cluster_id → list of alert indices.
            Cluster -1 contains remaining noise points.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self.labels_ is None:
            raise RuntimeError("Must call fit() before get_clusters().")

        clusters: Dict[int, List[int]] = {}
        for idx, label in enumerate(self.labels_):
            label_int = int(label)
            if label_int not in clusters:
                clusters[label_int] = []
            clusters[label_int].append(idx)

        return clusters

    def get_cluster_summary(
        self, cluster_id: int
    ) -> Dict[str, Any]:
        """Compute summary statistics for a specific cluster.

        Provides: size, time span, dominant severity, member indices,
        and representative alert (most central member).
        Cung cấp: kích thước, khoảng thời gian, mức nghiêm trọng chính, chỉ mục thành viên.

        Args:
            cluster_id: The cluster ID to summarize.

        Returns:
            Dictionary with cluster statistics:
                - cluster_id: int
                - size: number of alerts in the cluster
                - member_indices: list of alert indices
                - representative_index: index of the most central alert
                - dominant_severity: most common severity label (if metadata available)
                - severity_distribution: dict of severity → count
                - time_span_seconds: time range of alerts in seconds (if timestamps available)
                - mean_probability: average HDBSCAN membership probability

        Raises:
            RuntimeError: If fit() has not been called.
            ValueError: If cluster_id does not exist.
        """
        if self.labels_ is None:
            raise RuntimeError("Must call fit() before get_cluster_summary().")

        clusters = self.get_clusters()
        if cluster_id not in clusters:
            raise ValueError(
                f"Cluster {cluster_id} not found. "
                f"Available clusters: {sorted(clusters.keys())}"
            )

        member_indices = clusters[cluster_id]
        size = len(member_indices)

        summary: Dict[str, Any] = {
            "cluster_id": cluster_id,
            "size": size,
            "member_indices": member_indices,
        }

        # Representative alert: member with smallest average distance to others
        # Cảnh báo đại diện: thành viên có khoảng cách trung bình nhỏ nhất đến các thành viên khác
        if self._distance_matrix is not None and size > 1:
            sub_matrix = self._distance_matrix[
                np.ix_(member_indices, member_indices)
            ]
            avg_dists = sub_matrix.mean(axis=1)
            rep_local_idx = int(np.argmin(avg_dists))
            summary["representative_index"] = member_indices[rep_local_idx]
        else:
            summary["representative_index"] = (
                member_indices[0] if member_indices else None
            )

        # Membership probability / Xác suất thành viên
        if self.probabilities_ is not None:
            member_probs = self.probabilities_[member_indices]
            summary["mean_probability"] = float(np.mean(member_probs))
        else:
            summary["mean_probability"] = None

        # Severity distribution (from metadata) / Phân bố mức nghiêm trọng
        if self._metadata is not None and "severity" in self._metadata.columns:
            severities = self._metadata.iloc[member_indices]["severity"]
            severity_counts = severities.value_counts().to_dict()
            summary["severity_distribution"] = severity_counts
            summary["dominant_severity"] = (
                severities.mode().iloc[0] if not severities.empty else "unknown"
            )
        else:
            summary["severity_distribution"] = {}
            summary["dominant_severity"] = "unknown"

        # Time span (from metadata) / Khoảng thời gian
        if (
            self._metadata is not None
            and "parsed_timestamp" in self._metadata.columns
        ):
            ts = self._metadata.iloc[member_indices]["parsed_timestamp"]
            ts_valid = ts.dropna()
            if len(ts_valid) >= 2:
                time_span = (ts_valid.max() - ts_valid.min()).total_seconds()
                summary["time_span_seconds"] = float(time_span)
            else:
                summary["time_span_seconds"] = 0.0
        else:
            summary["time_span_seconds"] = None

        return summary

    def get_all_cluster_summaries(self) -> List[Dict[str, Any]]:
        """Get summaries for all clusters (excluding noise cluster -1).

        Returns:
            List of cluster summary dictionaries, sorted by cluster_id.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        clusters = self.get_clusters()
        summaries = []
        for cid in sorted(clusters.keys()):
            if cid == -1:
                continue  # Skip noise / Bỏ qua nhiễu
            summaries.append(self.get_cluster_summary(cid))
        return summaries

    # ------------------------------------------------------------------
    # Validation helpers / Các hàm kiểm tra hợp lệ
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_distance_matrix(matrix: np.ndarray) -> None:
        """Validate a precomputed distance matrix.

        Args:
            matrix: Matrix to validate.

        Raises:
            ValueError: If the matrix is not valid (not square, not symmetric,
                contains negative values, or diagonal is not zero).
        """
        if matrix is None or matrix.size == 0:
            raise ValueError("Distance matrix is empty or None.")

        if matrix.ndim != 2:
            raise ValueError(
                f"Distance matrix must be 2D, got {matrix.ndim}D."
            )

        n, m = matrix.shape
        if n != m:
            raise ValueError(
                f"Distance matrix must be square, got shape ({n}, {m})."
            )

        if np.any(matrix < 0):
            raise ValueError("Distance matrix contains negative values.")

        # Check approximate symmetry (allow floating point tolerance)
        # Kiểm tra tính đối xứng (cho phép sai số số thực)
        if not np.allclose(matrix, matrix.T, atol=1e-6):
            raise ValueError(
                "Distance matrix is not symmetric within tolerance 1e-6."
            )

        # Check zero diagonal / Kiểm tra đường chéo bằng 0
        if not np.allclose(np.diag(matrix), 0.0, atol=1e-8):
            raise ValueError("Distance matrix diagonal is not zero.")
