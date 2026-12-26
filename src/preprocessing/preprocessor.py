# -*- coding: utf-8 -*-
"""
Alert Preprocessor for AIOps Alert Clustering and Prioritization System.
Bộ tiền xử lý cảnh báo cho hệ thống phân cụm và ưu tiên cảnh báo AIOps.

This module handles:
- Text cleaning and normalization (lowercase, IP normalization, special char removal)
- Rich text representation creation from multiple alert fields
- Sentence-transformer embeddings (with TF-IDF fallback)
- Temporal distance matrix computation
- Combined semantic + temporal distance matrix computation

Author: Project B3 Team
"""

import re
import logging
import threading
import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import MinMaxScaler

# Attempt to import sentence-transformers; fall back to TF-IDF if unavailable
# Thử import sentence-transformers; nếu không có thì dùng TF-IDF thay thế
_SENTENCE_TRANSFORMERS_AVAILABLE = False
try:
    from sentence_transformers import SentenceTransformer
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    warnings.warn(
        "sentence-transformers not installed. "
        "Falling back to TF-IDF for embedding computation. "
        "Install with: pip install sentence-transformers",
        ImportWarning,
    )

logger = logging.getLogger(__name__)

# Cache model toàn cục theo thread-safe để tránh lỗi meta tensor khi nhiều tab Streamlit truy cập đồng thời
_ST_MODEL_CACHE: Dict[str, "SentenceTransformer"] = {}
_ST_MODEL_LOCK = threading.Lock()


class AlertPreprocessor:
    """Preprocesses raw alert DataFrames for downstream clustering.

    Cleans text fields, generates embeddings (sentence-transformer or TF-IDF),
    computes temporal distance matrices, and produces a combined distance matrix
    that blends semantic and temporal proximity.

    Attributes:
        model_name: Name of the sentence-transformer model to load.
        use_sentence_transformer: Whether to prefer sentence-transformers over TF-IDF.
        tfidf_vectorizer: Fitted TfidfVectorizer instance (populated after compute_tfidf).
        _st_model: Loaded SentenceTransformer model (lazy-initialized).
    """

    # Default fields that are combined into the rich text representation
    # Các trường mặc định được kết hợp thành biểu diễn văn bản phong phú
    TEXT_FIELDS: List[str] = [
        "alert_name",
        "severity",
        "instance",
        "description",
        "labels",
    ]

    # Regex pattern to match IPv4 addresses / Mẫu regex cho địa chỉ IPv4
    _IP_PATTERN = re.compile(
        r"\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(:\d+)?\b"
    )

    # Regex pattern to strip non-alphanumeric chars (keep spaces, dots, colons)
    _SPECIAL_CHAR_PATTERN = re.compile(r"[^a-z0-9\s\.\:\_\-]")

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        use_sentence_transformer: bool = True,
        tfidf_max_features: int = 5000,
        tfidf_ngram_range: Tuple[int, int] = (1, 2),
    ) -> None:
        """Initialize the AlertPreprocessor.

        Args:
            model_name: HuggingFace sentence-transformer model identifier.
            use_sentence_transformer: If True, prefer sentence-transformers.
                Falls back to TF-IDF automatically if the library is missing.
            tfidf_max_features: Maximum number of features for TF-IDF vectorizer.
            tfidf_ngram_range: N-gram range for TF-IDF vectorizer.
        """
        self.model_name = model_name
        self.use_sentence_transformer = (
            use_sentence_transformer and _SENTENCE_TRANSFORMERS_AVAILABLE
        )
        self.tfidf_max_features = tfidf_max_features
        self.tfidf_ngram_range = tfidf_ngram_range

        # Lazy-loaded models / Mô hình được tải khi cần
        self._st_model: Optional["SentenceTransformer"] = None
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None

        # Store preprocessing outputs / Lưu kết quả tiền xử lý
        self._processed_df: Optional[pd.DataFrame] = None
        self._texts: Optional[List[str]] = None
        self._embeddings: Optional[np.ndarray] = None
        self._timestamps: Optional[np.ndarray] = None
        self.last_tau_seconds: float = 300.0

        if self.use_sentence_transformer:
            logger.info(
                "Will use sentence-transformer model: %s", self.model_name
            )
        else:
            logger.info("Will use TF-IDF vectorizer as embedding backend.")

    # ------------------------------------------------------------------
    # Text cleaning utilities / Các tiện ích làm sạch văn bản
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_ip(text: str) -> str:
        """Replace specific IP addresses with a generic token.

        This prevents the model from memorizing specific IPs and improves
        generalization across different infrastructure environments.
        Thay thế IP cụ thể bằng token chung để cải thiện khả năng tổng quát hóa.

        Args:
            text: Input text possibly containing IP addresses.

        Returns:
            Text with IPs replaced by 'IP_ADDR' tokens.
        """
        return AlertPreprocessor._IP_PATTERN.sub(r"IP_ADDR\2", text)

    @staticmethod
    def _clean_text(text: str) -> str:
        """Clean and normalize a single text string.

        Steps:
            1. Convert to lowercase
            2. Normalize IP addresses
            3. Replace underscores/hyphens with spaces for better tokenization
            4. Remove special characters
            5. Collapse multiple spaces

        Args:
            text: Raw text string.

        Returns:
            Cleaned and normalized text string.
        """
        if not isinstance(text, str):
            return ""

        # Lowercase / Chuyển chữ thường
        text = text.lower().strip()

        # Normalize IPs / Chuẩn hóa IP
        text = AlertPreprocessor._normalize_ip(text)

        # Replace underscores and hyphens with spaces for better tokenization
        # Thay dấu gạch dưới và gạch ngang bằng dấu cách
        text = text.replace("_", " ").replace("-", " ")

        # Remove special characters / Xóa ký tự đặc biệt
        text = AlertPreprocessor._SPECIAL_CHAR_PATTERN.sub("", text)

        # Collapse whitespace / Thu gọn khoảng trắng
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def _safe_get_field(self, row: pd.Series, field: str) -> str:
        """Safely extract a field value from a DataFrame row.

        Handles missing fields, NaN values, dict/list types (e.g., labels).
        Xử lý an toàn các trường bị thiếu, giá trị NaN, kiểu dict/list.

        Args:
            row: A pandas Series representing one alert.
            field: Name of the field to extract.

        Returns:
            String representation of the field value, or empty string.
        """
        if field not in row.index:
            return ""
        val = row[field]
        if pd.isna(val) if not isinstance(val, (dict, list)) else False:
            return ""
        if isinstance(val, dict):
            # Convert dict labels to "key=value" pairs
            # Chuyển đổi nhãn dict thành cặp "key=value"
            return " ".join(f"{k}={v}" for k, v in val.items())
        if isinstance(val, list):
            return " ".join(str(v) for v in val)
        return str(val)

    def _build_rich_text(self, row: pd.Series) -> str:
        """Build a rich text representation from multiple alert fields.

        Combines alert_name, severity, instance, description, and labels
        into a single cleaned text string for embedding generation.
        Kết hợp nhiều trường thành một chuỗi văn bản phong phú để tạo embedding.

        Args:
            row: A pandas Series representing one alert.

        Returns:
            Cleaned concatenated text string.
        """
        parts: List[str] = []
        for field in self.TEXT_FIELDS:
            value = self._safe_get_field(row, field)
            if value:
                parts.append(f"{field}: {value}")

        raw_text = " | ".join(parts)
        return self._clean_text(raw_text)

    # ------------------------------------------------------------------
    # Main preprocessing pipeline / Pipeline tiền xử lý chính
    # ------------------------------------------------------------------

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the full preprocessing pipeline on a raw alert DataFrame.

        Steps:
            1. Validate and copy input DataFrame
            2. Clean individual text fields
            3. Build rich text representation
            4. Parse and normalize timestamps
            5. Store results for downstream use

        Args:
            df: Raw alert DataFrame. Expected columns may include:
                alert_name, severity, instance, description, labels,
                starts_at or timestamp.

        Returns:
            Preprocessed DataFrame with additional columns:
                - cleaned_* for each text field
                - rich_text: combined cleaned text
                - parsed_timestamp: normalized datetime

        Raises:
            ValueError: If the input DataFrame is empty.
        """
        if df is None or df.empty:
            logger.warning("Received empty DataFrame. Returning empty result.")
            return pd.DataFrame()

        logger.info("Preprocessing %d alerts...", len(df))
        result = df.copy()

        # Clean individual text fields / Làm sạch từng trường văn bản
        for field in self.TEXT_FIELDS:
            if field in result.columns:
                result[f"cleaned_{field}"] = result[field].apply(
                    lambda x: self._clean_text(str(x)) if pd.notna(x) else ""
                )

        # Build rich text representations / Tạo biểu diễn văn bản phong phú
        rich_texts: List[str] = []
        for _, row in result.iterrows():
            rich_texts.append(self._build_rich_text(row))
        result["rich_text"] = rich_texts
        self._texts = rich_texts

        # Parse timestamps / Phân tích timestamp
        timestamp_col = None
        for candidate in ["starts_at", "timestamp", "startsAt", "created_at"]:
            if candidate in result.columns:
                timestamp_col = candidate
                break

        if timestamp_col is not None:
            result["parsed_timestamp"] = pd.to_datetime(
                result[timestamp_col], errors="coerce", utc=True
            )
            # Fill NaT with the median timestamp
            # Điền NaT bằng timestamp trung bình
            median_ts = result["parsed_timestamp"].dropna().median()
            if pd.notna(median_ts):
                result["parsed_timestamp"] = result["parsed_timestamp"].fillna(
                    median_ts
                )
            self._timestamps = (
                result["parsed_timestamp"]
                .astype("datetime64[ns, UTC]")
                .astype(np.int64)
                .values
                .astype(np.float64)
            )
        else:
            logger.warning(
                "No timestamp column found. Temporal features will be unavailable."
            )
            self._timestamps = None

        self._processed_df = result
        logger.info("Preprocessing complete. %d alerts processed.", len(result))
        return result

    # ------------------------------------------------------------------
    # Embedding computation / Tính toán embedding
    # ------------------------------------------------------------------

    def _load_st_model(self) -> "SentenceTransformer":
        """Lazy-load the SentenceTransformer model safely (thread-safe, no meta tensor).

        Returns:
            Loaded SentenceTransformer model instance.
        """
        if self._st_model is not None:
            return self._st_model

        with _ST_MODEL_LOCK:
            if self.model_name not in _ST_MODEL_CACHE:
                logger.info("Loading sentence-transformer model: %s", self.model_name)
                try:
                    _ST_MODEL_CACHE[self.model_name] = SentenceTransformer(
                        self.model_name,
                        device="cpu",
                        model_kwargs={"low_cpu_mem_usage": False},
                    )
                except TypeError:
                    _ST_MODEL_CACHE[self.model_name] = SentenceTransformer(
                        self.model_name,
                        device="cpu",
                    )
                logger.info("Model loaded successfully.")
            self._st_model = _ST_MODEL_CACHE[self.model_name]
        return self._st_model

    def compute_embeddings(
        self,
        texts: List[str],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Compute dense embeddings for a list of texts.

        Uses sentence-transformers if available, otherwise falls back to TF-IDF.
        Sử dụng sentence-transformers nếu có, nếu không dùng TF-IDF thay thế.

        Args:
            texts: List of cleaned text strings.
            batch_size: Batch size for sentence-transformer inference.
            show_progress: Whether to show a progress bar during encoding.

        Returns:
            2D numpy array of shape (n_texts, embedding_dim).

        Raises:
            ValueError: If the texts list is empty.
        """
        if not texts:
            raise ValueError("Cannot compute embeddings for an empty text list.")

        # Filter out empty strings; keep track of indices
        # Lọc chuỗi rỗng, theo dõi chỉ số
        non_empty_mask = [bool(t.strip()) for t in texts]
        non_empty_texts = [t for t, m in zip(texts, non_empty_mask) if m]

        if not non_empty_texts:
            logger.warning(
                "All texts are empty. Returning zero embeddings."
            )
            return np.zeros((len(texts), 1), dtype=np.float32)

        if self.use_sentence_transformer:
            logger.info(
                "Computing sentence-transformer embeddings for %d texts...",
                len(non_empty_texts),
            )
            model = self._load_st_model()
            non_empty_embeddings = model.encode(
                non_empty_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        else:
            logger.info(
                "Computing TF-IDF embeddings (fallback) for %d texts...",
                len(non_empty_texts),
            )
            non_empty_embeddings = self.compute_tfidf(non_empty_texts)

        # Reconstruct full embedding array, filling zeros for empty texts
        # Tạo lại mảng embedding đầy đủ, điền 0 cho chuỗi rỗng
        embed_dim = non_empty_embeddings.shape[1]
        full_embeddings = np.zeros(
            (len(texts), embed_dim), dtype=np.float32
        )
        idx = 0
        for i, mask_val in enumerate(non_empty_mask):
            if mask_val:
                full_embeddings[i] = non_empty_embeddings[idx]
                idx += 1

        self._embeddings = full_embeddings
        logger.info(
            "Embeddings computed: shape=%s", full_embeddings.shape
        )
        return full_embeddings

    def compute_tfidf(self, texts: List[str]) -> np.ndarray:
        """Compute TF-IDF vectors for a list of texts.

        Can be used as a baseline embedding method or as a fallback when
        sentence-transformers is not available.
        Có thể dùng làm phương pháp embedding cơ sở hoặc dự phòng.

        Args:
            texts: List of cleaned text strings.

        Returns:
            2D numpy array of shape (n_texts, n_features) - dense TF-IDF matrix.

        Raises:
            ValueError: If the texts list is empty.
        """
        if not texts:
            raise ValueError("Cannot compute TF-IDF for an empty text list.")

        logger.info("Fitting TF-IDF vectorizer on %d texts...", len(texts))

        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.tfidf_max_features,
            ngram_range=self.tfidf_ngram_range,
            stop_words="english",
            sublinear_tf=True,
            dtype=np.float32,
        )

        tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)

        # Convert sparse to dense for compatibility with distance computations
        # Chuyển ma trận thưa sang ma trận dày để tương thích
        dense_matrix = tfidf_matrix.toarray()

        logger.info(
            "TF-IDF matrix computed: shape=%s, vocabulary_size=%d",
            dense_matrix.shape,
            len(self.tfidf_vectorizer.vocabulary_),
        )
        return dense_matrix

    # ------------------------------------------------------------------
    # Distance matrix computation / Tính toán ma trận khoảng cách
    # ------------------------------------------------------------------

    def compute_temporal_matrix(
        self, timestamps: np.ndarray, tau_seconds: float = 300.0
    ) -> np.ndarray:
        """Compute a normalized temporal distance matrix between alerts.

        Uses exponential decay:
            D_time(i, j) = 1 - exp(-|t_i - t_j| / tau)
        where |t_i - t_j| is in seconds and tau defaults to 300s (5 minutes).
        Tính ma trận khoảng cách thời gian theo hàm suy giảm mũ, chuẩn hóa về [0, 1).

        Args:
            timestamps: 1D numpy array of timestamps as float64
                (nanoseconds since epoch from pandas datetime64).
            tau_seconds: Decay constant in seconds (default: 300.0).

        Returns:
            2D numpy array of shape (n, n) with temporal distances in [0, 1).

        Raises:
            ValueError: If the timestamps array is empty or has wrong shape.
        """
        if timestamps is None or len(timestamps) == 0:
            raise ValueError("Cannot compute temporal matrix for empty timestamps.")

        timestamps = np.asarray(timestamps, dtype=np.float64).ravel()
        n = len(timestamps)

        if n == 1:
            return np.zeros((1, 1), dtype=np.float64)

        # Convert nanoseconds to seconds and compute pairwise absolute diffs
        # Chuyển nanosecond sang giây và tính khoảng cách thời gian tuyệt đối theo cặp
        timestamps_sec = timestamps / 1e9
        dt_seconds = squareform(
            pdist(timestamps_sec.reshape(-1, 1), metric="euclidean")
        )

        # Exponential decay kernel: 1 - exp(-dt / tau)
        tau = max(float(tau_seconds), 1.0)
        temporal_distances = 1.0 - np.exp(-dt_seconds / tau)
        np.fill_diagonal(temporal_distances, 0.0)

        logger.info(
            "Temporal distance matrix computed (exp decay tau=%.0fs): shape=%s",
            tau,
            temporal_distances.shape,
        )
        return temporal_distances

    def compute_combined_distance_matrix(
        self,
        embeddings: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        alpha: float = 0.6,
        tau_seconds: Optional[float] = None,
    ) -> np.ndarray:
        """Compute a combined distance matrix blending semantic and temporal proximity.

        Formula:
            combined_distance = alpha * semantic_distance + (1 - alpha) * temporal_distance

        If timestamps are not available, returns pure semantic distance.
        When tau_seconds is None, uses an adaptive decay constant:
            tau = min(300.0, max(30.0, total_span_seconds / 6.0))
        so multi-hour logs retain tau=300s (5 minutes), while short real-time
        lab captures scale proportionally instead of collapsing into one window.

        Args:
            embeddings: 2D numpy array of shape (n, d) - alert embeddings.
            timestamps: Optional 1D numpy array of timestamps (float64 nanoseconds).
                If None, only semantic distance is used.
            alpha: Weight for semantic distance in [0, 1].
                alpha=1.0 means purely semantic, alpha=0.0 means purely temporal.
                Default is 0.6 (60% semantic, 40% temporal).
            tau_seconds: Optional exponential decay constant in seconds.
                If None, computed adaptively from the observation time span.

        Returns:
            2D numpy array of shape (n, n) with combined distances in [0, 1].

        Raises:
            ValueError: If alpha is not in [0, 1] or embeddings are empty.
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")

        if embeddings is None or len(embeddings) == 0:
            raise ValueError("Cannot compute distance matrix for empty embeddings.")

        n = len(embeddings)
        if n == 1:
            return np.zeros((1, 1), dtype=np.float64)

        # Compute semantic (cosine) distance matrix / Tính ma trận khoảng cách cosine
        logger.info("Computing cosine distance matrix for %d embeddings...", n)
        semantic_distances = cosine_distances(embeddings)

        # Clip to [0, 1] to handle floating point errors
        # Cắt về [0, 1] để xử lý lỗi số thực
        semantic_distances = np.clip(semantic_distances, 0.0, 1.0)

        # Normalize semantic distances to [0, 1] / Chuẩn hóa về [0, 1]
        max_sem = semantic_distances.max()
        if max_sem > 0:
            semantic_distances = semantic_distances / max_sem

        if timestamps is None or alpha == 1.0:
            logger.info(
                "No timestamps or alpha=1.0. Using pure semantic distance."
            )
            return semantic_distances

        # Determine effective temporal decay tau / Xác định hằng số suy giảm thời gian tau
        if tau_seconds is None:
            ts_arr = np.asarray(timestamps, dtype=np.float64).ravel()
            span_sec = float((ts_arr.max() - ts_arr.min()) / 1e9) if len(ts_arr) > 1 else 0.0
            effective_tau = min(300.0, max(30.0, span_sec / 6.0)) if span_sec > 0 else 300.0
        else:
            effective_tau = max(1.0, float(tau_seconds))
        self.last_tau_seconds = effective_tau

        # Compute temporal distance matrix / Tính ma trận khoảng cách thời gian
        temporal_distances = self.compute_temporal_matrix(timestamps, tau_seconds=effective_tau)

        # Combine / Kết hợp
        combined = alpha * semantic_distances + (1.0 - alpha) * temporal_distances

        # Ensure symmetry and zero diagonal
        # Đảm bảo tính đối xứng và đường chéo bằng 0
        combined = (combined + combined.T) / 2.0
        np.fill_diagonal(combined, 0.0)

        logger.info(
            "Combined distance matrix computed: alpha=%.2f, tau=%.1fs, shape=%s",
            alpha,
            effective_tau,
            combined.shape,
        )
        return combined

    # ------------------------------------------------------------------
    # Convenience properties / Thuộc tính tiện ích
    # ------------------------------------------------------------------

    @property
    def processed_df(self) -> Optional[pd.DataFrame]:
        """Return the preprocessed DataFrame (None if preprocess() not called)."""
        return self._processed_df

    @property
    def texts(self) -> Optional[List[str]]:
        """Return the list of rich text representations."""
        return self._texts

    @property
    def embeddings(self) -> Optional[np.ndarray]:
        """Return the computed embeddings (None if not yet computed)."""
        return self._embeddings

    @property
    def timestamps(self) -> Optional[np.ndarray]:
        """Return the parsed timestamps as float64 numpy array."""
        return self._timestamps
