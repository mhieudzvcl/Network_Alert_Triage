# -*- coding: utf-8 -*-
"""
LLM Client - Client tích hợp LLM đa backend
=============================================

Hỗ trợ nhiều backend LLM (Google Gemini, OpenAI, Ollama) với:
    - Retry logic với exponential backoff
    - Rate limiting cấu hình được
    - Theo dõi sử dụng token và ước tính chi phí
    - Phân tích phản hồi robust (JSON + regex fallback)
    - Ghi log tất cả tương tác với LLM

Supports multiple LLM backends with retry logic, rate limiting,
token tracking, robust response parsing, and comprehensive logging.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.llm.prompts import (
    SYSTEM_PROMPT,
    build_analysis_prompt,
    build_batch_triage_prompt,
    build_comparison_prompt,
)

# ---------------------------------------------------------------------------
# Logger configuration / Cấu hình logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes - Các lớp dữ liệu
# =============================================================================

@dataclass
class TokenUsage:
    """
    Theo dõi sử dụng token cho một lần gọi LLM.
    Tracks token usage for a single LLM call.
    """
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated_cost_usd=self.estimated_cost_usd + other.estimated_cost_usd,
        )


@dataclass
class IncidentAnalysis:
    """
    Kết quả phân tích sự cố từ LLM.
    Structured incident analysis result from the LLM.
    """
    root_cause: str = ""
    priority: str = "P4"  # P1-Critical, P2-High, P3-Medium, P4-Low
    priority_justification: str = ""
    impact_summary: str = ""
    affected_services: List[str] = field(default_factory=list)
    incident_summary: str = ""
    remediation_steps: List[str] = field(default_factory=list)
    confidence_score: float = 0.0
    raw_reasoning: Dict[str, str] = field(default_factory=dict)
    escalation_needed: bool = False
    escalation_reason: str = ""
    additional_data_needed: List[str] = field(default_factory=list)
    token_usage: Optional[TokenUsage] = None
    cluster_id: str = ""
    analysis_timestamp: str = ""
    llm_provider: str = ""
    llm_model: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi sang dict để serialize / Convert to dict for serialization."""
        return {
            "root_cause": self.root_cause,
            "priority": self.priority,
            "priority_justification": self.priority_justification,
            "impact_summary": self.impact_summary,
            "affected_services": self.affected_services,
            "incident_summary": self.incident_summary,
            "remediation_steps": self.remediation_steps,
            "confidence_score": self.confidence_score,
            "raw_reasoning": self.raw_reasoning,
            "escalation_needed": self.escalation_needed,
            "escalation_reason": self.escalation_reason,
            "additional_data_needed": self.additional_data_needed,
            "cluster_id": self.cluster_id,
            "analysis_timestamp": self.analysis_timestamp,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "token_usage": {
                "prompt_tokens": self.token_usage.prompt_tokens,
                "completion_tokens": self.token_usage.completion_tokens,
                "total_tokens": self.token_usage.total_tokens,
                "estimated_cost_usd": self.token_usage.estimated_cost_usd,
            } if self.token_usage else None,
        }


@dataclass
class MergeDecision:
    """
    Quyết định hợp nhất hai cụm từ LLM.
    Merge decision for two alert clusters from the LLM.
    """
    should_merge: bool = False
    confidence: float = 0.0
    reasoning: Dict[str, str] = field(default_factory=dict)
    merge_justification: str = ""
    suggested_primary_cluster: str = ""
    combined_root_cause: str = ""
    token_usage: Optional[TokenUsage] = None

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi sang dict / Convert to dict."""
        return {
            "should_merge": self.should_merge,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "merge_justification": self.merge_justification,
            "suggested_primary_cluster": self.suggested_primary_cluster,
            "combined_root_cause": self.combined_root_cause,
        }


@dataclass
class TriageReport:
    """
    Báo cáo phân loại hàng loạt cho bàn giao NOC.
    Batch triage report for NOC handoff.
    """
    prioritized_incidents: List[Dict[str, Any]] = field(default_factory=list)
    overall_situation_summary: str = ""
    escalation_recommendations: List[Dict[str, Any]] = field(default_factory=list)
    staff_allocation_plan: Dict[str, Any] = field(default_factory=dict)
    cross_incident_observations: str = ""
    recommended_communications: List[Dict[str, Any]] = field(default_factory=list)
    token_usage: Optional[TokenUsage] = None
    report_timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi sang dict / Convert to dict."""
        return {
            "prioritized_incidents": self.prioritized_incidents,
            "overall_situation_summary": self.overall_situation_summary,
            "escalation_recommendations": self.escalation_recommendations,
            "staff_allocation_plan": self.staff_allocation_plan,
            "cross_incident_observations": self.cross_incident_observations,
            "recommended_communications": self.recommended_communications,
            "report_timestamp": self.report_timestamp,
        }


# =============================================================================
# Rate Limiter - Giới hạn tốc độ gọi API
# =============================================================================

class _RateLimiter:
    """
    Token-bucket rate limiter cho các lần gọi LLM API.
    Token-bucket rate limiter for LLM API calls.
    """

    def __init__(self, requests_per_minute: int = 60) -> None:
        self._rpm = max(1, requests_per_minute)
        self._interval = 60.0 / self._rpm
        self._lock = threading.Lock()
        self._last_call: float = 0.0

    def wait(self) -> None:
        """Chờ cho đến khi được phép gọi tiếp / Wait until the next call is allowed."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._interval:
                sleep_time = self._interval - elapsed
                logger.debug("Rate limiter sleeping %.2fs", sleep_time)
                time.sleep(sleep_time)
            self._last_call = time.monotonic()


# =============================================================================
# Cost estimation tables / Bảng ước tính chi phí
# =============================================================================

# Prices in USD per 1M tokens: (input_price, output_price)
_COST_TABLE: Dict[str, Tuple[float, float]] = {
    # Gemini models
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    # OpenAI models
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o1": (15.00, 60.00),
    "o1-mini": (3.00, 12.00),
    "o3-mini": (1.10, 4.40),
    # Ollama (local) – no cost
    "llama3": (0.0, 0.0),
    "llama3.1": (0.0, 0.0),
    "mistral": (0.0, 0.0),
    "mixtral": (0.0, 0.0),
    "phi3": (0.0, 0.0),
    "qwen2": (0.0, 0.0),
}


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """
    Ước tính chi phí dựa trên bảng giá.
    Estimate cost based on the pricing table.
    """
    prices = _COST_TABLE.get(model, (0.0, 0.0))
    input_cost = (prompt_tokens / 1_000_000) * prices[0]
    output_cost = (completion_tokens / 1_000_000) * prices[1]
    return round(input_cost + output_cost, 6)


# =============================================================================
# Response Parsing Utilities / Tiện ích phân tích phản hồi
# =============================================================================

def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    Trích xuất đối tượng JSON từ văn bản phản hồi LLM.
    Extract a JSON object from LLM response text.

    Tries multiple strategies:
    1. Direct JSON parse of the full text
    2. Extract from ```json ... ``` code blocks
    3. Find the first { ... } balanced block
    """
    # Strategy 1: direct parse / Chiến lược 1: phân tích trực tiếp
    try:
        return json.loads(text)  # type: ignore[no-any-return]
    except (json.JSONDecodeError, TypeError):
        pass

    # Strategy 2: code-block extraction / Chiến lược 2: trích từ code block
    code_block_pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    matches = re.findall(code_block_pattern, text, re.DOTALL)
    for match in matches:
        try:
            return json.loads(match)  # type: ignore[no-any-return]
        except (json.JSONDecodeError, TypeError):
            continue

    # Strategy 3: balanced braces / Chiến lược 3: dấu ngoặc cân bằng
    brace_start = text.find("{")
    if brace_start != -1:
        depth = 0
        for i in range(brace_start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[brace_start : i + 1])  # type: ignore[no-any-return]
                    except (json.JSONDecodeError, TypeError):
                        break

    return None


def _regex_extract_analysis(text: str) -> Dict[str, Any]:
    """
    Trích xuất các trường phân tích từ văn bản tự do bằng regex.
    Extract analysis fields from free-text using regex as a fallback.

    This is the fallback parser when JSON extraction fails. It tries to
    capture key fields from the LLM's unstructured response.
    """
    result: Dict[str, Any] = {}

    # Priority / Mức ưu tiên
    priority_match = re.search(r"\b(P[1-4])\b", text, re.IGNORECASE)
    result["priority"] = priority_match.group(1).upper() if priority_match else "P4"

    # Root cause / Nguyên nhân gốc
    root_cause_match = re.search(
        r"(?:root\s*cause|nguyên\s*nhân)[:\s]*(.+?)(?:\n|$)",
        text,
        re.IGNORECASE,
    )
    result["root_cause"] = root_cause_match.group(1).strip() if root_cause_match else text[:200]

    # Confidence / Độ tin cậy
    confidence_match = re.search(
        r"(?:confidence|độ\s*tin\s*cậy)[:\s]*([\d.]+)",
        text,
        re.IGNORECASE,
    )
    result["confidence_score"] = float(confidence_match.group(1)) if confidence_match else 0.5

    # Impact / Tác động
    impact_match = re.search(
        r"(?:impact|tác\s*động)[:\s]*(.+?)(?:\n|$)",
        text,
        re.IGNORECASE,
    )
    result["impact_summary"] = impact_match.group(1).strip() if impact_match else ""

    # Remediation steps / Bước khắc phục
    steps: List[str] = re.findall(
        r"(?:step\s*\d+|bước\s*\d+)[:\s]*(.+?)(?:\n|$)",
        text,
        re.IGNORECASE,
    )
    result["remediation_steps"] = steps if steps else []

    # Affected services / Dịch vụ bị ảnh hưởng
    services: List[str] = re.findall(
        r"(?:affected|ảnh\s*hưởng)[^:]*:\s*(.+?)(?:\n|$)",
        text,
        re.IGNORECASE,
    )
    result["affected_services"] = [s.strip() for s in services] if services else []

    return result


def _parse_incident_analysis(
    raw_text: str,
    cluster_id: str,
    provider: str,
    model: str,
    token_usage: Optional[TokenUsage] = None,
) -> IncidentAnalysis:
    """
    Phân tích phản hồi LLM thành IncidentAnalysis.
    Parse LLM response text into a structured IncidentAnalysis.

    Tries JSON parsing first, then falls back to regex extraction.
    """
    analysis = IncidentAnalysis(
        cluster_id=cluster_id,
        analysis_timestamp=datetime.now(timezone.utc).isoformat(),
        llm_provider=provider,
        llm_model=model,
        token_usage=token_usage,
    )

    # Attempt JSON extraction / Thử trích xuất JSON
    parsed = _extract_json_from_text(raw_text)

    if parsed is None:
        # Fallback to regex / Dự phòng bằng regex
        logger.warning(
            "JSON parsing failed for cluster %s, falling back to regex extraction",
            cluster_id,
        )
        parsed = _regex_extract_analysis(raw_text)
        analysis.raw_reasoning = {"raw_text": raw_text, "parse_method": "regex_fallback"}
    else:
        analysis.raw_reasoning = parsed.get("reasoning", {})

    analysis.root_cause = parsed.get("root_cause", "")
    analysis.priority = parsed.get("priority", "P4")
    analysis.priority_justification = parsed.get("priority_justification", "")
    analysis.impact_summary = parsed.get("impact_summary", "")
    analysis.affected_services = parsed.get("affected_services", [])
    analysis.incident_summary = parsed.get("incident_summary", "")
    analysis.remediation_steps = parsed.get("remediation_steps", [])
    analysis.confidence_score = float(parsed.get("confidence_score", 0.5))
    analysis.escalation_needed = bool(parsed.get("escalation_needed", False))
    analysis.escalation_reason = parsed.get("escalation_reason", "")
    analysis.additional_data_needed = parsed.get("additional_data_needed", [])

    # Validate priority value / Kiểm tra giá trị ưu tiên
    if analysis.priority not in ("P1", "P2", "P3", "P4"):
        logger.warning("Invalid priority '%s', defaulting to P4", analysis.priority)
        analysis.priority = "P4"

    # Clamp confidence / Giới hạn confidence 0-1
    analysis.confidence_score = max(0.0, min(1.0, analysis.confidence_score))

    return analysis


def _parse_merge_decision(
    raw_text: str,
    token_usage: Optional[TokenUsage] = None,
) -> MergeDecision:
    """
    Phân tích phản hồi LLM thành MergeDecision.
    Parse LLM response into a MergeDecision.
    """
    decision = MergeDecision(token_usage=token_usage)

    parsed = _extract_json_from_text(raw_text)
    if parsed is None:
        logger.warning("JSON parsing failed for merge decision, using defaults")
        # Try simple regex / Thử regex đơn giản
        merge_match = re.search(r"should_merge[\"'\s:]+\s*(true|false)", raw_text, re.IGNORECASE)
        decision.should_merge = (
            merge_match.group(1).lower() == "true" if merge_match else False
        )
        conf_match = re.search(r"confidence[\"'\s:]+\s*([\d.]+)", raw_text, re.IGNORECASE)
        decision.confidence = float(conf_match.group(1)) if conf_match else 0.3
        decision.merge_justification = raw_text[:500]
        return decision

    decision.should_merge = bool(parsed.get("should_merge", False))
    decision.confidence = float(parsed.get("confidence", 0.0))
    decision.reasoning = parsed.get("reasoning", {})
    decision.merge_justification = parsed.get("merge_justification", "")
    decision.suggested_primary_cluster = parsed.get("suggested_primary_cluster", "")
    decision.combined_root_cause = parsed.get("combined_root_cause", "")

    return decision


def _parse_triage_report(
    raw_text: str,
    token_usage: Optional[TokenUsage] = None,
) -> TriageReport:
    """
    Phân tích phản hồi LLM thành TriageReport.
    Parse LLM response into a TriageReport.
    """
    report = TriageReport(
        report_timestamp=datetime.now(timezone.utc).isoformat(),
        token_usage=token_usage,
    )

    parsed = _extract_json_from_text(raw_text)
    if parsed is None:
        logger.warning("JSON parsing failed for triage report, using raw text as summary")
        report.overall_situation_summary = raw_text[:2000]
        return report

    report.overall_situation_summary = parsed.get("overall_situation_summary", "")
    report.prioritized_incidents = parsed.get("prioritized_incidents", [])
    report.escalation_recommendations = parsed.get("escalation_recommendations", [])
    report.staff_allocation_plan = parsed.get("staff_allocation_plan", {})
    report.cross_incident_observations = parsed.get("cross_incident_observations", "")
    report.recommended_communications = parsed.get("recommended_communications", [])

    return report


# =============================================================================
# Rule-based Fallback / Dự phòng dựa trên quy tắc
# =============================================================================

def _rule_based_analysis(alerts: List[Dict[str, Any]], cluster_id: str) -> IncidentAnalysis:
    """
    Phân tích dựa trên quy tắc khi LLM không khả dụng.
    Rule-based fallback analysis when the LLM is unavailable.

    Uses keyword matching and severity counting to produce a basic analysis.
    """
    logger.info("Using rule-based fallback for cluster %s", cluster_id)

    # Count severities / Đếm mức độ nghiêm trọng
    severity_counts: Dict[str, int] = {}
    sources: set[str] = set()
    messages: List[str] = []
    for alert in alerts:
        sev = str(alert.get("severity", "info")).lower()
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        sources.add(str(alert.get("source", "unknown")))
        messages.append(str(alert.get("message", "")))

    combined_text = " ".join(messages).lower()

    # Determine priority from severity distribution and keywords
    # Xác định ưu tiên từ phân bố severity và từ khóa
    critical_count = severity_counts.get("critical", 0)
    warning_count = severity_counts.get("warning", 0)
    num_alerts = len(alerts)

    # Keyword-based priority boosting / Tăng ưu tiên dựa trên từ khóa
    p1_keywords = [
        "outage", "down", "unreachable", "data loss", "security breach",
        "ransomware", "dDoS", "complete failure", "bgp session down",
    ]
    p2_keywords = [
        "expired", "certificate", "degradation", "failover", "no redundancy",
        "high error rate", "disk full", "memory exhausted",
    ]

    is_p1 = any(kw in combined_text for kw in p1_keywords)
    is_p2 = any(kw in combined_text for kw in p2_keywords)

    if critical_count >= 3 or (critical_count >= 1 and is_p1):
        priority = "P1"
    elif critical_count >= 1 or is_p2 or (warning_count >= 3 and len(sources) > 2):
        priority = "P2"
    elif warning_count >= 2 or num_alerts >= 5:
        priority = "P3"
    else:
        priority = "P4"

    # Build a basic root cause from the first critical alert or first alert
    # Xây dựng nguyên nhân gốc cơ bản
    first_critical = next(
        (a for a in alerts if str(a.get("severity", "")).lower() == "critical"),
        alerts[0] if alerts else {},
    )
    root_cause = (
        f"Alert from {first_critical.get('source', 'unknown')}: "
        f"{first_critical.get('message', 'No message')}"
    )

    # Build remediation steps based on keywords
    # Xây dựng bước khắc phục dựa trên từ khóa
    remediation: List[str] = [
        f"Step 1: Investigate the primary alert source ({first_critical.get('source', 'unknown')})",
        "Step 2: Check service status and connectivity",
        "Step 3: Review system logs for additional context",
    ]
    if "certificate" in combined_text or "expired" in combined_text:
        remediation.append("Step 4: Renew or replace expired certificates")
    if "cpu" in combined_text:
        remediation.append("Step 4: Identify and address high CPU processes")
    if "disk" in combined_text or "storage" in combined_text:
        remediation.append("Step 4: Free disk space or expand storage")
    if "memory" in combined_text:
        remediation.append("Step 4: Investigate memory usage and restart services if needed")

    return IncidentAnalysis(
        root_cause=root_cause,
        priority=priority,
        priority_justification=(
            f"Rule-based: {critical_count} critical, {warning_count} warning alerts "
            f"across {len(sources)} sources"
        ),
        impact_summary=f"Affects {len(sources)} source(s): {', '.join(sorted(sources))}",
        affected_services=sorted(sources),
        incident_summary=(
            f"Cluster {cluster_id} contains {num_alerts} alerts "
            f"({critical_count} critical, {warning_count} warning) "
            f"from {len(sources)} source(s). "
            f"Primary alert: {first_critical.get('message', 'N/A')}. "
            f"Assigned {priority} via rule-based analysis."
        ),
        remediation_steps=remediation,
        confidence_score=0.4,  # Low confidence for rule-based / Độ tin cậy thấp
        raw_reasoning={"method": "rule_based_fallback", "severity_counts": severity_counts},
        escalation_needed=(priority in ("P1", "P2")),
        escalation_reason=(
            f"Auto-escalation: {priority} incident detected via rule-based analysis"
            if priority in ("P1", "P2")
            else ""
        ),
        cluster_id=cluster_id,
        analysis_timestamp=datetime.now(timezone.utc).isoformat(),
        llm_provider="rule_based_fallback",
        llm_model="none",
    )


# =============================================================================
# LLM Client - Client chính
# =============================================================================

_GROQ_INCIDENT_RESPONSE_FORMAT = {'type': 'json_schema',
 'json_schema': {'name': 'incident_analysis',
                 'strict': True,
                 'schema': {'type': 'object',
                            'properties': {'reasoning': {'type': 'object',
                                                         'properties': {'timeline_analysis': {'type': 'string',
                                                                                              'description': 'Brief '
                                                                                                             'chronology '
                                                                                                             'of '
                                                                                                             'the '
                                                                                                             'observed '
                                                                                                             'alerts'},
                                                                        'root_cause_analysis': {'type': 'string',
                                                                                                'description': 'Brief '
                                                                                                               'evidence '
                                                                                                               'supporting '
                                                                                                               'the '
                                                                                                               'probable '
                                                                                                               'cause'},
                                                                        'impact_analysis': {'type': 'string',
                                                                                            'description': 'Brief '
                                                                                                           'explanation '
                                                                                                           'of '
                                                                                                           'the '
                                                                                                           'observed '
                                                                                                           'impact'}},
                                                         'required': ['timeline_analysis',
                                                                      'root_cause_analysis',
                                                                      'impact_analysis'],
                                                         'additionalProperties': False},
                                           'root_cause': {'type': 'string',
                                                          'description': 'Nonempty probable root '
                                                                         'cause; state uncertainty '
                                                                         'if evidence is '
                                                                         'insufficient'},
                                           'priority': {'type': 'string',
                                                        'enum': ['P1', 'P2', 'P3', 'P4']},
                                           'priority_justification': {'type': 'string',
                                                                      'description': 'Justification '
                                                                                     'based on the '
                                                                                     'provided '
                                                                                     'alerts'},
                                           'impact_summary': {'type': 'string'},
                                           'affected_services': {'type': 'array',
                                                                 'items': {'type': 'string'}},
                                           'incident_summary': {'type': 'string',
                                                                'description': 'Nonempty concise '
                                                                               'NOC handoff '
                                                                               'summary'},
                                           'remediation_steps': {'type': 'array',
                                                                 'items': {'type': 'string'},
                                                                 'description': 'At least one '
                                                                                'concrete, safe, '
                                                                                'actionable '
                                                                                'validation or '
                                                                                'remediation step'},
                                           'confidence_score': {'type': 'number'},
                                           'escalation_needed': {'type': 'boolean'},
                                           'escalation_reason': {'type': 'string'},
                                           'additional_data_needed': {'type': 'array',
                                                                      'items': {'type': 'string'}}},
                            'required': ['reasoning',
                                         'root_cause',
                                         'priority',
                                         'priority_justification',
                                         'impact_summary',
                                         'affected_services',
                                         'incident_summary',
                                         'remediation_steps',
                                         'confidence_score',
                                         'escalation_needed',
                                         'escalation_reason',
                                         'additional_data_needed'],
                            'additionalProperties': False}}}


class LLMClient:
    """
    Client tích hợp LLM đa backend cho phân tích cảnh báo AIOps.
    Multi-backend LLM client for AIOps alert analysis.

    Supported providers:
        - ``gemini``: Google Gemini API (default model: gemini-2.0-flash)
        - ``openai``: OpenAI API (default model: gpt-4o-mini)
        - ``ollama``: Local Ollama server (default model: llama3)

    Configuration via environment variables or constructor ``config`` dict:
        - ``LLM_PROVIDER``: Provider name
        - ``LLM_API_KEY``: API key for cloud providers
        - ``LLM_MODEL``: Model name override
        - ``LLM_BASE_URL``: Base URL override (primarily for Ollama)
        - ``LLM_TEMPERATURE``: Sampling temperature (default 0.2)
        - ``LLM_MAX_TOKENS``: Max output tokens (default 4096)
        - ``LLM_RPM``: Requests per minute rate limit (default 60)
        - ``LLM_MAX_RETRIES``: Maximum retry attempts (default 3)
        - ``LLM_TIMEOUT``: Request timeout in seconds (default 120)

    Example::

        client = LLMClient(config={"LLM_PROVIDER": "gemini", "LLM_API_KEY": "..."})
        analysis = client.analyze_cluster(alerts_list)
    """

    # Default models per provider / Model mặc định theo provider
    _DEFAULT_MODELS: Dict[str, str] = {
        "gemini": "gemini-3.8-flash",
        "openai": "gpt-4o-mini",
        "groq": "openai/gpt-oss-120b",
        "ollama": "llama3",
    }

    # Default base URLs / URL cơ sở mặc định
    _DEFAULT_URLS: Dict[str, str] = {
        "gemini": "https://generativelanguage.googleapis.com",
        "openai": "https://api.openai.com",
        "groq": "https://api.groq.com/openai/v1",
        "ollama": "http://localhost:11434",
    }

    def __init__(self, config: Optional[Dict[str, str]] = None) -> None:
        """
        Khởi tạo LLMClient với cấu hình từ dict hoặc biến môi trường.
        Initialize LLMClient with configuration from dict or environment variables.

        Args:
            config: Optional configuration dictionary. Falls back to env vars.
        """
        try:
            from dotenv import load_dotenv
            load_dotenv("config/.env", override=False)
            load_dotenv(".env", override=False)
        except ImportError:
            pass

        cfg = config or {}

        self._provider: str = cfg.get("LLM_PROVIDER", os.getenv("LLM_PROVIDER", "gemini")).lower()
        if self._provider not in ("gemini", "openai", "groq", "ollama"):
            raise ValueError(
                f"Unsupported LLM provider '{self._provider}'. "
                f"Supported: gemini, openai, groq, ollama"
            )

        self._model: str = cfg.get(
            "LLM_MODEL",
            os.getenv("LLM_MODEL", self._DEFAULT_MODELS.get(self._provider, "gemini-3.8-flash")),
        )

        # Tự động nạp đúng API key & Base URL cho Gemini / OpenAI / Groq / OpenRouter
        explicit_key = cfg.get("LLM_API_KEY") or os.getenv("LLM_API_KEY") or ""
        explicit_url = cfg.get("LLM_BASE_URL") or os.getenv("LLM_BASE_URL") or ""

        if self._provider == "gemini":
            self._api_key = explicit_key or os.getenv("GEMINI_API_KEY", "")
            self._base_url = explicit_url or self._DEFAULT_URLS["gemini"]
        elif self._provider == "groq":
            self._api_key = explicit_key or os.getenv("GROQ_API_KEY", "")
            self._base_url = explicit_url or self._DEFAULT_URLS["groq"]
        elif self._provider == "openai":
            openai_key = explicit_key or os.getenv("OPENAI_API_KEY", "")
            if openai_key:
                self._api_key = openai_key
                self._base_url = explicit_url or self._DEFAULT_URLS["openai"]
            elif os.getenv("GROQ_API_KEY"):
                # Tự động chuyển sang Groq nếu người dùng dùng provider=openai nhưng chỉ đặt GROQ_API_KEY trong config/.env
                self._api_key = os.getenv("GROQ_API_KEY", "")
                self._base_url = explicit_url or self._DEFAULT_URLS["groq"]
                logger.info("Detected GROQ_API_KEY in environment; routing OpenAI-compatible requests to Groq.")
            elif os.getenv("OPENROUTER_API_KEY"):
                self._api_key = os.getenv("OPENROUTER_API_KEY", "")
                self._base_url = explicit_url or "https://openrouter.ai/api/v1"
                logger.info("Detected OPENROUTER_API_KEY in environment; routing OpenAI-compatible requests to OpenRouter.")
            else:
                self._api_key = ""
                self._base_url = explicit_url or self._DEFAULT_URLS["openai"]
        else:
            self._api_key = ""
            self._base_url = explicit_url or os.getenv("OLLAMA_BASE_URL", self._DEFAULT_URLS["ollama"])

        if self._provider in ("gemini", "openai", "groq") and not self._api_key:
            logger.warning(
                "No API key configured for provider '%s'. "
                "Set LLM_API_KEY / GEMINI_API_KEY / GROQ_API_KEY / OPENAI_API_KEY in config/.env.",
                self._provider,
            )
        self._temperature: float = float(
            cfg.get("LLM_TEMPERATURE", os.getenv("LLM_TEMPERATURE", "0.2"))
        )
        self._max_tokens: int = int(
            cfg.get("LLM_MAX_TOKENS", os.getenv("LLM_MAX_TOKENS", "4096"))
        )
        self._max_retries: int = int(
            cfg.get("LLM_MAX_RETRIES", os.getenv("LLM_MAX_RETRIES", "3"))
        )
        self._timeout: int = int(
            cfg.get("LLM_TIMEOUT", os.getenv("LLM_TIMEOUT", "120"))
        )

        rpm = int(cfg.get("LLM_RPM", os.getenv("LLM_RPM", "60")))
        self._rate_limiter = _RateLimiter(requests_per_minute=rpm)

        # Cumulative token usage / Tổng sử dụng token tích lũy
        self._total_usage = TokenUsage()
        self._call_count: int = 0
        self._usage_lock = threading.Lock()

        logger.info(
            "LLMClient initialized: provider=%s, model=%s, base_url=%s, "
            "temperature=%.2f, max_tokens=%d, max_retries=%d, rpm=%d",
            self._provider,
            self._model,
            self._base_url,
            self._temperature,
            self._max_tokens,
            self._max_retries,
            rpm,
        )

    # ------------------------------------------------------------------
    # Properties / Thuộc tính
    # ------------------------------------------------------------------

    @property
    def provider(self) -> str:
        """Tên provider hiện tại / Current provider name."""
        return self._provider

    @property
    def model(self) -> str:
        """Tên model hiện tại / Current model name."""
        return self._model

    @property
    def total_usage(self) -> TokenUsage:
        """Tổng sử dụng token tích lũy / Cumulative token usage."""
        with self._usage_lock:
            return TokenUsage(
                prompt_tokens=self._total_usage.prompt_tokens,
                completion_tokens=self._total_usage.completion_tokens,
                total_tokens=self._total_usage.total_tokens,
                estimated_cost_usd=self._total_usage.estimated_cost_usd,
            )

    @property
    def call_count(self) -> int:
        """Số lần gọi API / Number of API calls made."""
        with self._usage_lock:
            return self._call_count

    # ------------------------------------------------------------------
    # Core LLM call with retry / Gọi LLM cốt lõi có retry
    # ------------------------------------------------------------------

    def _call_llm(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict[str, Any]] = None) -> Tuple[str, TokenUsage]:
        """
        Gọi LLM API với retry logic và exponential backoff.
        Call the LLM API with retry logic and exponential backoff.

        Args:
            system_prompt: System prompt establishing the role.
            user_prompt: User prompt with the analysis request.

        Returns:
            Tuple of (response_text, token_usage).

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        last_exception: Optional[Exception] = None

        for attempt in range(1, self._max_retries + 1):
            try:
                # Rate limiting / Giới hạn tốc độ
                self._rate_limiter.wait()

                logger.info(
                    "LLM call attempt %d/%d (provider=%s, model=%s)",
                    attempt,
                    self._max_retries,
                    self._provider,
                    self._model,
                )

                response_text, usage = (
                    self._dispatch_call(system_prompt, user_prompt, response_format=response_format)
                    if response_format is not None
                    else self._dispatch_call(system_prompt, user_prompt)
                )

                # Track usage / Theo dõi sử dụng
                with self._usage_lock:
                    self._total_usage = self._total_usage + usage
                    self._call_count += 1

                logger.info(
                    "LLM call successful: tokens=%d, cost=$%.6f",
                    usage.total_tokens,
                    usage.estimated_cost_usd,
                )
                logger.debug("LLM response (first 500 chars): %s", response_text[:500])

                return response_text, usage

            except Exception as exc:
                last_exception = exc
                err_msg = str(exc)
                if attempt < self._max_retries:
                    # Nếu dính HTTP 429 rate-limit có gợi ý thời gian chờ ("try again in Xs"), chờ đúng mốc đó
                    retry_match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", err_msg, re.IGNORECASE)
                    if retry_match and "429" in err_msg:
                        backoff = min(65.0, float(retry_match.group(1)) + 1.5)
                    else:
                        # Exponential backoff: 2^attempt seconds (2, 4, 8, ...)
                        backoff = float(2 ** attempt)
                    logger.warning(
                        "LLM call attempt %d failed: %s. Retrying in %.1fs...",
                        attempt,
                        err_msg,
                        backoff,
                    )
                    time.sleep(backoff)
                else:
                    logger.error(
                        "LLM call failed after %d attempts: %s",
                        self._max_retries,
                        err_msg,
                    )

        raise RuntimeError(
            f"LLM call failed after {self._max_retries} retries: {last_exception}"
        )

    def _dispatch_call(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict[str, Any]] = None) -> Tuple[str, TokenUsage]:
        """
        Điều phối cuộc gọi đến backend tương ứng.
        Dispatch the call to the appropriate backend.
        """
        if self._provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt)
        elif self._provider in ("openai", "groq"):
            return (
                self._call_openai(system_prompt, user_prompt, response_format=response_format)
                if response_format is not None
                else self._call_openai(system_prompt, user_prompt)
            )
        elif self._provider == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        else:
            raise ValueError(f"Unknown provider: {self._provider}")

    # ------------------------------------------------------------------
    # Google Gemini backend
    # ------------------------------------------------------------------

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> Tuple[str, TokenUsage]:
        """
        Gọi Google Gemini API.
        Call the Google Gemini API using the REST endpoint.
        """
        import urllib.request
        import urllib.error

        url = (
            f"{self._base_url}/v1beta/models/{self._model}:generateContent"
            f"?key={self._api_key}"
        )

        payload: Dict[str, Any] = {
            "contents": [
                {"role": "user", "parts": [{"text": user_prompt}]},
            ],
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "generationConfig": {
                "temperature": self._temperature,
                "maxOutputTokens": self._max_tokens,
                "responseMimeType": "text/plain",
            },
        }

        request_body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise RuntimeError(
                f"Gemini API HTTP {exc.code}: {error_body[:500]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Gemini API connection error: {exc.reason}") from exc

        # Extract text from response / Trích xuất văn bản từ phản hồi
        candidates = response_data.get("candidates", [])
        if not candidates:
            raise RuntimeError(
                f"Gemini returned no candidates: {json.dumps(response_data)[:500]}"
            )

        parts = candidates[0].get("content", {}).get("parts", [])
        response_text = "".join(p.get("text", "") for p in parts)

        # Token usage / Sử dụng token
        usage_meta = response_data.get("usageMetadata", {})
        prompt_tokens = int(usage_meta.get("promptTokenCount", 0))
        completion_tokens = int(usage_meta.get("candidatesTokenCount", 0))
        total_tokens = int(usage_meta.get("totalTokenCount", prompt_tokens + completion_tokens))

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=_estimate_cost(self._model, prompt_tokens, completion_tokens),
        )

        return response_text, usage

    # ------------------------------------------------------------------
    # OpenAI backend
    # ------------------------------------------------------------------

    def _call_openai(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict[str, Any]] = None) -> Tuple[str, TokenUsage]:
        """
        Gọi OpenAI Chat Completions API.
        Call the OpenAI Chat Completions API.
        """
        import urllib.request
        import urllib.error

        base = self._base_url.rstrip("/")
        url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"

        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }

        if response_format is not None:
            payload["response_format"] = response_format

        request_body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=request_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
                "User-Agent": "AIOps-Alert-Triage/1.0",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise RuntimeError(
                f"OpenAI API HTTP {exc.code}: {error_body[:500]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI API connection error: {exc.reason}") from exc

        # Extract response / Trích xuất phản hồi
        choices = response_data.get("choices", [])
        if not choices:
            raise RuntimeError(
                f"OpenAI returned no choices: {json.dumps(response_data)[:500]}"
            )

        finish_reason = choices[0].get("finish_reason")
        if finish_reason not in (None, "stop"):
            logger.warning("LLM response ended with finish_reason=%s", finish_reason)
        response_text = choices[0].get("message", {}).get("content", "")

        # Token usage / Sử dụng token
        usage_data = response_data.get("usage", {})
        prompt_tokens = int(usage_data.get("prompt_tokens", 0))
        completion_tokens = int(usage_data.get("completion_tokens", 0))
        total_tokens = int(usage_data.get("total_tokens", prompt_tokens + completion_tokens))

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=_estimate_cost(self._model, prompt_tokens, completion_tokens),
        )

        return response_text, usage

    # ------------------------------------------------------------------
    # Ollama backend
    # ------------------------------------------------------------------

    def _call_ollama(self, system_prompt: str, user_prompt: str) -> Tuple[str, TokenUsage]:
        """
        Gọi Ollama local API.
        Call the local Ollama API.
        """
        import urllib.request
        import urllib.error

        url = f"{self._base_url}/api/chat"

        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }

        request_body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise RuntimeError(
                f"Ollama API HTTP {exc.code}: {error_body[:500]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama API connection error: {exc.reason}") from exc

        # Extract response / Trích xuất phản hồi
        response_text = response_data.get("message", {}).get("content", "")

        # Ollama provides eval_count, prompt_eval_count
        prompt_tokens = int(response_data.get("prompt_eval_count", 0))
        completion_tokens = int(response_data.get("eval_count", 0))
        total_tokens = prompt_tokens + completion_tokens

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=0.0,  # Local Ollama is free / Ollama cục bộ miễn phí
        )

        return response_text, usage

    # ------------------------------------------------------------------
    # Public API Methods / Các phương thức API công khai
    # ------------------------------------------------------------------

    def analyze_cluster(
        self,
        alerts_in_cluster: List[Dict[str, Any]],
        cluster_id: str = "unknown",
        include_few_shot: bool = True,
    ) -> IncidentAnalysis:
        """
        Phân tích một cụm cảnh báo để xác định nguyên nhân gốc và mức ưu tiên.
        Analyze a cluster of alerts to identify root cause and priority.

        Takes a list of alert dicts, formats them with the Chain-of-Thought prompt,
        calls the LLM, and parses the response into a structured IncidentAnalysis.

        Falls back to rule-based analysis if the LLM call fails after all retries.

        Args:
            alerts_in_cluster: List of alert dictionaries. Each should contain at
                minimum ``alert_id``, ``timestamp``, ``source``, ``severity``,
                ``message``.
            cluster_id: Unique identifier for this cluster.
            include_few_shot: Whether to include few-shot examples in the prompt
                (increases token usage but improves quality).

        Returns:
            Structured IncidentAnalysis with root cause, priority, remediation, etc.
        """
        if not alerts_in_cluster:
            logger.warning("Empty alert list for cluster %s", cluster_id)
            return IncidentAnalysis(
                cluster_id=cluster_id,
                priority="P4",
                root_cause="No alerts provided",
                incident_summary="Empty cluster — no alerts to analyze.",
                analysis_timestamp=datetime.now(timezone.utc).isoformat(),
                llm_provider=self._provider,
                llm_model=self._model,
            )

        # Build metadata / Xây dựng metadata
        is_groq = "groq.com" in self._base_url.lower()
        # Nén JSON gọn trên Groq để tiết kiệm token TPM (giảm ~40% số token khoảng trắng)
        alerts_json = (
            json.dumps(alerts_in_cluster, separators=(",", ":"), ensure_ascii=False)
            if is_groq
            else json.dumps(alerts_in_cluster, indent=2, ensure_ascii=False)
        )
        sources: set[str] = {
            str(a.get("instance") or a.get("source", "unknown"))
            for a in alerts_in_cluster
        }
        timestamps = [str(a.get("timestamp", "")) for a in alerts_in_cluster if a.get("timestamp")]
        if timestamps:
            time_span = f"{min(timestamps)} → {max(timestamps)}"
        else:
            time_span = "unknown"

        # Trên Groq free tier, dùng zero-shot CoT gọn hơn để tránh chạm ngưỡng TPM
        use_few_shot = include_few_shot and (not is_groq)

        user_prompt = build_analysis_prompt(
            alerts_json=alerts_json,
            cluster_id=cluster_id,
            alert_count=len(alerts_in_cluster),
            time_span=time_span,
            unique_sources=", ".join(sorted(sources)),
            include_few_shot=use_few_shot,
        )

        try:
            if is_groq and self._model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
                response_text, usage = self._call_llm(
                    SYSTEM_PROMPT,
                    user_prompt + "\nReturn all required fields. Provide a concise nonempty root cause, "
                    "incident summary and at least one safe remediation or validation action.",
                    response_format=_GROQ_INCIDENT_RESPONSE_FORMAT,
                )
            else:
                response_text, usage = self._call_llm(SYSTEM_PROMPT, user_prompt)
            return _parse_incident_analysis(
                raw_text=response_text,
                cluster_id=cluster_id,
                provider=self._provider,
                model=self._model,
                token_usage=usage,
            )
        except RuntimeError:
            logger.error(
                "LLM analysis failed for cluster %s, falling back to rule-based",
                cluster_id,
            )
            return _rule_based_analysis(alerts_in_cluster, cluster_id)

    def compare_clusters(
        self,
        cluster_a: List[Dict[str, Any]],
        cluster_b: List[Dict[str, Any]],
        cluster_a_id: str = "cluster_a",
        cluster_b_id: str = "cluster_b",
    ) -> MergeDecision:
        """
        So sánh hai cụm để quyết định có nên hợp nhất không.
        Compare two clusters to determine if they should be merged.

        Args:
            cluster_a: List of alert dicts for cluster A.
            cluster_b: List of alert dicts for cluster B.
            cluster_a_id: Identifier for cluster A.
            cluster_b_id: Identifier for cluster B.

        Returns:
            MergeDecision with should_merge flag and justification.
        """
        a_json = json.dumps(cluster_a, indent=2, ensure_ascii=False)
        b_json = json.dumps(cluster_b, indent=2, ensure_ascii=False)

        a_timestamps = [str(a.get("timestamp", "")) for a in cluster_a if a.get("timestamp")]
        b_timestamps = [str(a.get("timestamp", "")) for a in cluster_b if a.get("timestamp")]

        a_range = f"{min(a_timestamps)} → {max(a_timestamps)}" if a_timestamps else "unknown"
        b_range = f"{min(b_timestamps)} → {max(b_timestamps)}" if b_timestamps else "unknown"

        user_prompt = build_comparison_prompt(
            cluster_a_json=a_json,
            cluster_b_json=b_json,
            cluster_a_id=cluster_a_id,
            cluster_b_id=cluster_b_id,
            cluster_a_count=len(cluster_a),
            cluster_b_count=len(cluster_b),
            cluster_a_time_range=a_range,
            cluster_b_time_range=b_range,
        )

        try:
            response_text, usage = self._call_llm(SYSTEM_PROMPT, user_prompt)
            decision = _parse_merge_decision(response_text, usage)
            return decision
        except RuntimeError:
            logger.error(
                "LLM comparison failed for %s vs %s, defaulting to no-merge",
                cluster_a_id,
                cluster_b_id,
            )
            return MergeDecision(
                should_merge=False,
                confidence=0.0,
                merge_justification="LLM unavailable — defaulting to no merge",
            )

    def batch_triage(
        self,
        incidents: List[IncidentAnalysis],
        staff_count: int = 3,
        maintenance_windows: str = "None",
    ) -> TriageReport:
        """
        Phân loại hàng loạt nhiều sự cố và tạo báo cáo ưu tiên cho NOC.
        Batch triage multiple incidents and produce a prioritized report for NOC handoff.

        Args:
            incidents: List of IncidentAnalysis results to triage.
            staff_count: Number of available NOC staff.
            maintenance_windows: Description of ongoing maintenance windows.

        Returns:
            TriageReport with prioritized incidents and staffing recommendations.
        """
        if not incidents:
            return TriageReport(
                overall_situation_summary="No active incidents. All systems operating normally.",
                report_timestamp=datetime.now(timezone.utc).isoformat(),
            )

        # Convert to serializable summaries / Chuyển sang dạng tóm tắt có thể serialize
        incident_summaries = []
        for inc in incidents:
            incident_summaries.append({
                "cluster_id": inc.cluster_id,
                "priority": inc.priority,
                "root_cause": inc.root_cause,
                "impact_summary": inc.impact_summary,
                "affected_services": inc.affected_services,
                "incident_summary": inc.incident_summary,
                "confidence_score": inc.confidence_score,
                "escalation_needed": inc.escalation_needed,
            })

        incidents_json = json.dumps(incident_summaries, indent=2, ensure_ascii=False)
        current_time = datetime.now(timezone.utc).isoformat()

        user_prompt = build_batch_triage_prompt(
            incidents_json=incidents_json,
            current_time=current_time,
            staff_count=staff_count,
            maintenance_windows=maintenance_windows,
        )

        try:
            response_text, usage = self._call_llm(SYSTEM_PROMPT, user_prompt)
            report = _parse_triage_report(response_text, usage)
            return report
        except RuntimeError:
            logger.error("LLM batch triage failed, producing basic rule-based triage")
            return self._rule_based_triage(incidents, staff_count)

    def _rule_based_triage(
        self,
        incidents: List[IncidentAnalysis],
        staff_count: int,
    ) -> TriageReport:
        """
        Phân loại dự phòng dựa trên quy tắc khi LLM không khả dụng.
        Fallback rule-based triage when LLM is unavailable.
        """
        # Sort by priority (P1 first) / Sắp xếp theo ưu tiên (P1 trước)
        priority_order = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}
        sorted_incidents = sorted(
            incidents,
            key=lambda i: (priority_order.get(i.priority, 4), -i.confidence_score),
        )

        prioritized: List[Dict[str, Any]] = []
        escalations: List[Dict[str, Any]] = []

        for rank, inc in enumerate(sorted_incidents, 1):
            prioritized.append({
                "rank": rank,
                "incident_id": inc.cluster_id,
                "priority": inc.priority,
                "title": inc.root_cause[:100],
                "why_this_rank": f"Priority {inc.priority}, confidence {inc.confidence_score:.2f}",
                "immediate_actions": inc.remediation_steps[:2] if inc.remediation_steps else [],
            })
            if inc.escalation_needed:
                escalations.append({
                    "incident_id": inc.cluster_id,
                    "escalation_target": "On-call Engineering Manager",
                    "reason": inc.escalation_reason or f"{inc.priority} incident requires attention",
                    "urgency": "immediate" if inc.priority == "P1" else "within_1_hour",
                })

        p1_count = sum(1 for i in incidents if i.priority == "P1")
        p2_count = sum(1 for i in incidents if i.priority == "P2")
        summary = (
            f"Rule-based triage: {len(incidents)} active incidents "
            f"({p1_count} P1, {p2_count} P2). "
            f"{staff_count} NOC staff available. "
            f"LLM was unavailable; this is a simplified prioritization."
        )

        return TriageReport(
            prioritized_incidents=prioritized,
            overall_situation_summary=summary,
            escalation_recommendations=escalations,
            staff_allocation_plan={
                "summary": f"Allocate staff across top {min(staff_count, len(incidents))} incidents",
            },
            report_timestamp=datetime.now(timezone.utc).isoformat(),
        )

    # ------------------------------------------------------------------
    # Utility methods / Phương thức tiện ích
    # ------------------------------------------------------------------

    def get_usage_report(self) -> Dict[str, Any]:
        """
        Lấy báo cáo tổng hợp sử dụng token và chi phí.
        Get a cumulative usage and cost report.

        Returns:
            Dictionary with total tokens, cost, and call count.
        """
        usage = self.total_usage
        return {
            "provider": self._provider,
            "model": self._model,
            "total_calls": self.call_count,
            "total_prompt_tokens": usage.prompt_tokens,
            "total_completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "total_estimated_cost_usd": usage.estimated_cost_usd,
        }

    def health_check(self) -> Dict[str, Any]:
        """
        Kiểm tra kết nối đến LLM backend.
        Check connectivity to the LLM backend.

        Returns:
            Dictionary with status and diagnostic info.
        """
        result: Dict[str, Any] = {
            "provider": self._provider,
            "model": self._model,
            "base_url": self._base_url,
            "status": "unknown",
        }

        try:
            start = time.monotonic()
            response_text, usage = self._call_llm(
                system_prompt="You are a helpful assistant.",
                user_prompt='Respond with exactly: {"status": "ok"}',
            )
            elapsed = time.monotonic() - start
            result["status"] = "healthy"
            result["latency_seconds"] = round(elapsed, 3)
            result["response_preview"] = response_text[:200]
        except Exception as exc:
            result["status"] = "unhealthy"
            result["error"] = str(exc)

        return result

    def __repr__(self) -> str:
        return (
            f"LLMClient(provider='{self._provider}', model='{self._model}', "
            f"calls={self.call_count})"
        )
