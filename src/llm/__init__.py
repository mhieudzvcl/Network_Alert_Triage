# -*- coding: utf-8 -*-
"""
LLM Integration Module - Mô-đun tích hợp LLM
===============================================

Cung cấp khả năng tích hợp với các mô hình ngôn ngữ lớn (LLM) để phân tích
cụm cảnh báo, xác định nguyên nhân gốc, đánh giá mức độ ưu tiên và đề xuất
khắc phục sự cố.

Provides LLM integration for analyzing alert clusters, identifying root causes,
assessing priority levels, and suggesting remediation actions.

Supported backends:
    - Google Gemini API
    - OpenAI API
    - Local Ollama

Components:
    - prompts: Prompt templates cho các tác vụ phân tích (analysis prompt templates)
    - llm_client: LLMClient chính hỗ trợ nhiều backend (main client with multi-backend support)
    - mock_llm: MockLLMClient cho phát triển và kiểm thử (mock client for dev/testing)
"""

from src.llm.llm_client import (
    LLMClient,
    IncidentAnalysis,
    TriageReport,
    MergeDecision,
    TokenUsage,
)
from src.llm.mock_llm import MockLLMClient
from src.llm.prompts import (
    SYSTEM_PROMPT,
    CLUSTERING_ANALYSIS_PROMPT,
    FEW_SHOT_EXAMPLES,
    COMPARISON_PROMPT,
    BATCH_TRIAGE_PROMPT,
)

__all__ = [
    # Client classes / Các lớp client
    "LLMClient",
    "MockLLMClient",
    # Data classes / Các lớp dữ liệu
    "IncidentAnalysis",
    "TriageReport",
    "MergeDecision",
    "TokenUsage",
    # Prompt templates / Các mẫu prompt
    "SYSTEM_PROMPT",
    "CLUSTERING_ANALYSIS_PROMPT",
    "FEW_SHOT_EXAMPLES",
    "COMPARISON_PROMPT",
    "BATCH_TRIAGE_PROMPT",
]
