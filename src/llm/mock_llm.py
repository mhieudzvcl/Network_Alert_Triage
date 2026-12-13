# -*- coding: utf-8 -*-
"""
Mock LLM Client - Client LLM giả lập cho thử nghiệm và phát triển
================================================================

Mô phỏng phản hồi của LLM bằng luật heuristic thông minh và phân tích từ khóa,
giúp chạy kiểm thử, demo và chạy thực nghiệm mà không cần API key hoặc kết nối mạng.

Simulates LLM responses using rule-based heuristics and keyword matching,
enabling fast offline testing and zero-cost development.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.llm.llm_client import (
    IncidentAnalysis,
    MergeDecision,
    TokenUsage,
    TriageReport,
)

logger = logging.getLogger(__name__)


class MockLLMClient:
    """
    Mock LLM client có interface tương thích 100% với LLMClient.
    Sử dụng heuristic để phân tích alert và gán mức độ ưu tiên hợp lý.
    """

    def __init__(
        self,
        provider: str = "mock",
        model: str = "mock-gpt-4o",
        **kwargs: Any,
    ) -> None:
        self._provider = provider
        self._model = model
        self.call_count = 0
        self.total_usage = TokenUsage()
        logger.info("Khởi tạo MockLLMClient (offline mode)")

    def analyze_cluster(
        self,
        alerts: List[Dict[str, Any]],
        cluster_id: Optional[str] = None,
        topology_context: Optional[str] = None,
    ) -> IncidentAnalysis:
        """
        Phân tích cụm cảnh báo bằng heuristic thông minh.
        """
        self.call_count += 1
        cid = str(cluster_id) if cluster_id is not None else "mock-cluster-0"

        if not alerts:
            return IncidentAnalysis(
                cluster_id=cid,
                root_cause="Không có cảnh báo nào trong cụm",
                priority="P4",
                incident_summary="Cụm trống rỗng.",
                analysis_timestamp=datetime.now(timezone.utc).isoformat(),
                llm_provider=self._provider,
                llm_model=self._model,
            )

        # 1. Thống kê severity
        severities = [str(a.get("severity", "")).lower() for a in alerts]
        has_critical = "critical" in severities
        has_warning = "warning" in severities
        instances = list(set(str(a.get("instance", "unknown")) for a in alerts))
        alert_names = [str(a.get("alert_name", "")) for a in alerts]

        # 2. Heuristic tìm Root Cause: Tìm cảnh báo sớm nhất hoặc có is_root_cause=True
        root_alert = None
        for a in alerts:
            if a.get("is_root_cause") is True:
                root_alert = a
                break

        if not root_alert:
            # Sắp xếp theo timestamp tìm alert sớm nhất
            try:
                sorted_alerts = sorted(
                    alerts,
                    key=lambda x: str(x.get("timestamp", ""))
                )
                root_alert = sorted_alerts[0]
            except Exception:
                root_alert = alerts[0]

        root_cause_desc = root_alert.get("description") or root_alert.get("alert_name", "Unknown error")
        root_inst = root_alert.get("instance", "unknown-device")
        root_name = root_alert.get("alert_name", "Alert")

        # 3. Heuristic gán Priority
        if has_critical and (len(instances) > 2 or "core" in root_inst.lower() or "LinkDown" in root_name or "BGP" in root_name):
            priority = "P1"
            priority_just = "Sự cố cấp P1 do ảnh hưởng diện rộng lên thiết bị lõi hoặc hạ tầng mạng thiết yếu."
        elif has_critical:
            priority = "P2"
            priority_just = "Sự cố cấp P2 do có cảnh báo Critical nhưng phạm vi ảnh hưởng chỉ giới hạn ở 1-2 dịch vụ."
        elif has_warning:
            priority = "P3"
            priority_just = "Sự cố cấp P3 với các cảnh báo Warning về tài nguyên hoặc suy giảm hiệu năng nhẹ."
        else:
            priority = "P4"
            priority_just = "Sự cố cấp P4 chứa các thông báo thông tin (Info) cần theo dõi định kỳ."

        # 4. Sinh bản tóm tắt incident
        summary_text = (
            f"Phát hiện sự cố xuất phát từ thiết bị {root_inst} với hiện tượng {root_name}. "
            f"Sự cố đã kéo theo {len(alerts) - 1} cảnh báo lan truyền trên {len(instances)} thiết bị liên quan. "
            f"Nguyên nhân gốc sơ bộ: {root_cause_desc}."
        )

        impact_summary = (
            f"Ảnh hưởng đến {len(instances)} nút mạng: {', '.join(instances[:4])}"
            f"{'...' if len(instances) > 4 else ''}."
        )

        remediation_steps = [
            f"1. Kiểm tra trạng thái vật lý và cấu hình của {root_inst}.",
            f"2. Xác nhận dịch vụ phụ thuộc trên các node {', '.join(instances[:2])}.",
            "3. Khởi động lại dịch vụ hoặc chuyển tuyến đường dự phòng (failover) nếu cần thiết.",
            "4. Theo dõi giảm tải cảnh báo sau khi phục hồi.",
        ]

        # Giả lập token usage
        mock_usage = TokenUsage(
            prompt_tokens=len(alerts) * 45,
            completion_tokens=180,
            total_tokens=(len(alerts) * 45) + 180,
            estimated_cost_usd=0.0,
        )
        self.total_usage += mock_usage

        return IncidentAnalysis(
            cluster_id=cid,
            root_cause=f"{root_inst}: {root_name} ({root_cause_desc})",
            priority=priority,
            priority_justification=priority_just,
            impact_summary=impact_summary,
            affected_services=instances[:5],
            incident_summary=summary_text,
            remediation_steps=remediation_steps,
            confidence_score=0.92 if has_critical else 0.85,
            raw_reasoning={
                "event_chain_analysis": f"Root alert xuất hiện sớm nhất tại {root_inst}.",
                "root_cause_determination": f"Phân tích chuỗi lan truyền chỉ ra {root_name} tại {root_inst} là nguồn gốc.",
            },
            escalation_needed=(priority in ["P1", "P2"]),
            escalation_reason="Yêu cầu can thiệp ngay từ nhóm kỹ sư trực hạ tầng mạng." if priority in ["P1", "P2"] else "",
            token_usage=mock_usage,
            analysis_timestamp=datetime.now(timezone.utc).isoformat(),
            llm_provider=self._provider,
            llm_model=self._model,
        )

    def batch_triage(
        self,
        incidents: List[IncidentAnalysis],
        on_call_engineer: Optional[str] = "Kỹ sư trực NOC",
        staff_count: int = 3,
    ) -> TriageReport:
        """
        Phân loại và xếp ưu tiên cho nhiều sự cố.
        """
        self.call_count += 1
        p_order = {"P1": 1, "P2": 2, "P3": 3, "P4": 4}
        sorted_incidents = sorted(
            incidents,
            key=lambda x: (p_order.get(x.priority, 99), -x.confidence_score)
        )

        prioritized = []
        for rank, inc in enumerate(sorted_incidents, 1):
            prioritized.append({
                "rank": rank,
                "cluster_id": inc.cluster_id,
                "priority": inc.priority,
                "root_cause": inc.root_cause,
                "assigned_to": f"Kỹ sư L{min(3, rank)}",
            })

        overall_summary = (
            f"Tổng quan ca trực: Ghi nhận {len(incidents)} sự cố đang hoạt động. "
            f"Trong đó có {sum(1 for i in incidents if i.priority == 'P1')} sự cố P1 cần xử lý khẩn cấp."
        )

        escalations = [
            {"cluster_id": inc.cluster_id, "action": f"Báo cáo Lead NOC xử lý sự cố {inc.priority}"}
            for inc in incidents if inc.priority in ["P1", "P2"]
        ]

        mock_usage = TokenUsage(prompt_tokens=250, completion_tokens=100, total_tokens=350)
        self.total_usage += mock_usage

        return TriageReport(
            prioritized_incidents=prioritized,
            overall_situation_summary=overall_summary,
            escalation_recommendations=escalations,
            staff_allocation_plan={"total_staff": staff_count, "strategy": "Ưu tiên giải quyết P1 trước"},
            cross_incident_observations="Các sự cố có dấu hiệu độc lập về mặt thời gian.",
            token_usage=mock_usage,
            report_timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def compare_clusters(
        self,
        cluster_a_alerts: List[Dict],
        cluster_b_alerts: List[Dict],
    ) -> MergeDecision:
        """
        So sánh xem hai cụm có nên hợp nhất hay không.
        """
        self.call_count += 1
        inst_a = set(a.get("instance", "") for a in cluster_a_alerts)
        inst_b = set(b.get("instance", "") for b in cluster_b_alerts)

        common_instances = inst_a.intersection(inst_b)
        should_merge = len(common_instances) > 0 and len(common_instances) / max(len(inst_a), len(inst_b)) > 0.5

        return MergeDecision(
            should_merge=should_merge,
            confidence=0.85 if should_merge else 0.75,
            reasoning={"common_hosts": list(common_instances)},
            merge_justification="Hai cụm chia sẻ đa số các thiết bị bị lỗi đồng thời." if should_merge else "Hai cụm hoạt động trên các hạ tầng tách biệt.",
            combined_root_cause="Sự cố cascade trên hạ tầng dùng chung" if should_merge else "",
            token_usage=TokenUsage(prompt_tokens=120, completion_tokens=40, total_tokens=160),
        )

    def get_usage_report(self) -> Dict[str, Any]:
        """Báo cáo sử dụng token."""
        return {
            "provider": self._provider,
            "model": self._model,
            "total_calls": self.call_count,
            "total_prompt_tokens": self.total_usage.prompt_tokens,
            "total_completion_tokens": self.total_usage.completion_tokens,
            "total_tokens": self.total_usage.total_tokens,
            "total_estimated_cost_usd": 0.0,
        }

    def health_check(self) -> Dict[str, Any]:
        """Kiểm tra sức khỏe client."""
        return {
            "provider": self._provider,
            "model": self._model,
            "status": "healthy",
            "mode": "mock",
        }

