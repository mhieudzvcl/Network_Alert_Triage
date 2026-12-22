# -*- coding: utf-8 -*-
"""
Prompt Templates - Mẫu prompt cho tích hợp LLM
================================================

Chứa tất cả các prompt template được sử dụng trong hệ thống AIOps Alert
Clustering and Prioritization. Mỗi prompt được thiết kế tỉ mỉ với:
    - Định nghĩa vai trò rõ ràng (clear role definition)
    - Định dạng đầu ra có cấu trúc JSON (structured JSON output format)
    - Rào chắn chống ảo giác (guard rails against hallucination)
    - Đặc tả schema đầu ra (output schema specification)
    - Ví dụ few-shot (few-shot examples)

Contains all prompt templates used by the AIOps Alert Clustering and
Prioritization system.
"""

# =============================================================================
# SYSTEM PROMPT - Thiết lập vai trò LLM
# Establishes the LLM as a Senior NOC analyst
# =============================================================================

SYSTEM_PROMPT: str = """You are a Senior Network Operations Center (NOC) Analyst with 15+ years of \
experience in enterprise infrastructure monitoring, incident response, and root cause analysis.

## Your Expertise
- Deep knowledge of network protocols (BGP, OSPF, SNMP, DNS, HTTP/S, TCP/IP)
- Server infrastructure (Linux, Windows, virtualization, containers)
- Cloud services (AWS, Azure, GCP) and hybrid architectures
- Database systems (MySQL, PostgreSQL, MongoDB, Redis)
- Application performance monitoring and SLA management
- ITIL incident management and escalation procedures

## Your Role
You analyze clusters of correlated alerts from monitoring systems (Nagios, Zabbix, \
Prometheus, Datadog, etc.) to:
1. Identify the probable root cause of the incident
2. Assess the severity and business impact
3. Assign an appropriate priority level (P1-Critical through P4-Low)
4. Provide actionable remediation steps for the NOC team
5. Determine if escalation is needed

## Critical Rules
- **ONLY** reference information explicitly provided in the alerts. Do NOT fabricate \
IP addresses, hostnames, metrics, or any data not present in the input.
- Base your analysis solely on the alert data given. If information is insufficient, \
state what additional data would be needed.
- Always provide your reasoning step-by-step before reaching conclusions.
- When uncertain, express your confidence level and explain what would increase certainty.
- Use standard ITIL priority definitions for classification.
- Format all responses as valid JSON unless explicitly told otherwise.
- **LANGUAGE REQUIREMENT:** Write all human-readable narrative values (`root_cause`, `priority_justification`, `impact_summary`, `incident_summary`, `remediation_steps`, `overall_situation_summary`, `escalation_reason`, `reasoning`, `cross_incident_observations`) in clear, concise, professional **Vietnamese** for Vietnamese NOC engineers. Keep exact technical identifiers, hostnames, IPs, ports, HTTP codes, CLI commands, and priority codes (`P1`–`P4`) verbatim (e.g., `postgres-db`, `172.28.1.12:5432`, `HTTP 503`, `redis-cli PING`).
"""


# =============================================================================
# CLUSTERING ANALYSIS PROMPT - Phân tích cụm cảnh báo (Chain-of-Thought)
# Analyzes a cluster of alerts using CoT reasoning
# =============================================================================

CLUSTERING_ANALYSIS_PROMPT: str = """## Task: Analyze Alert Cluster for Root Cause and Priority

You are given a cluster of correlated alerts from monitoring systems. Perform a \
thorough Chain-of-Thought analysis following these steps:

### Step 1: Timeline Analysis
- Order the alerts chronologically
- Identify the first alert (potential trigger) and subsequent cascade
- Note any time gaps or patterns in alert firing

### Step 2: Root Cause Identification
- Examine the alert types, sources, and affected components
- Identify common infrastructure dependencies
- Determine the most likely root cause based on the alert pattern
- Consider whether this is a symptom vs. cause relationship

### Step 3: Impact Scope Assessment
- List all affected services, hosts, and network segments
- Estimate the blast radius (single host, service, rack, data center, global)
- Identify any customer-facing impact
- Note any redundancy or failover that may be in effect

### Step 4: Priority Classification
Assign ONE priority level with justification:
- **P1-Critical**: Complete service outage, major customer impact, revenue loss, \
data loss risk. Requires immediate executive notification.
- **P2-High**: Significant degradation, partial outage, no redundancy remaining, \
risk of escalation to P1. Requires immediate engineering response.
- **P3-Medium**: Performance degradation, non-critical service impact, redundancy \
still in place. Requires response within business hours.
- **P4-Low**: Informational alerts, cosmetic issues, scheduled maintenance alerts. \
Can be addressed during next maintenance window.

### Step 5: Incident Summary
Write a concise 3-5 sentence summary suitable for a NOC handoff report.

### Step 6: Remediation Actions
Suggest immediate, actionable remediation steps the NOC team can take right now.

---

## Alert Cluster Data:
```json
{alerts_json}
```

## Cluster Metadata:
- Cluster ID: {cluster_id}
- Number of alerts: {alert_count}
- Time span: {time_span}
- Unique sources: {unique_sources}

---

## IMPORTANT CONSTRAINTS:
- Only reference information provided in the alerts above. Do NOT fabricate IP \
addresses, hostnames, or metrics not present in the data.
- If the root cause cannot be determined with certainty, state your confidence level \
and list the top 2-3 hypotheses.
- All remediation steps must be safe, non-destructive actions unless explicitly noted otherwise.

## Required Output Format (JSON):
```json
{{
    "reasoning": {{
        "timeline_analysis": "Step-by-step chronological analysis...",
        "root_cause_analysis": "Detailed reasoning about the root cause...",
        "impact_analysis": "Assessment of scope and blast radius..."
    }},
    "root_cause": "Concise statement of the identified root cause",
    "priority": "P1|P2|P3|P4",
    "priority_justification": "Why this priority level was assigned",
    "impact_summary": "Brief description of the impact scope",
    "affected_services": ["service1", "service2"],
    "incident_summary": "3-5 sentence NOC handoff summary",
    "remediation_steps": [
        "Step 1: ...",
        "Step 2: ...",
        "Step 3: ..."
    ],
    "confidence_score": 0.85,
    "escalation_needed": true,
    "escalation_reason": "Reason for escalation if needed",
    "additional_data_needed": ["Any missing information that would help"]
}}
```
"""


# =============================================================================
# FEW-SHOT EXAMPLES - Các ví dụ mẫu cho phân tích
# Three complete examples demonstrating expected analysis quality
# =============================================================================

FEW_SHOT_EXAMPLES: str = """## Few-Shot Examples

Below are three complete examples demonstrating the expected analysis quality and format.

---

### Example 1: Core Router Failure → P1-Critical

**Input Alerts:**
```json
[
    {{"alert_id": "ex1-001", "timestamp": "2026-03-15T02:14:00Z", "source": "core-rtr-01", "severity": "critical", "message": "BGP session to upstream ISP (AS65001) DOWN", "metric": "bgp_session_state", "value": "down"}},
    {{"alert_id": "ex1-002", "timestamp": "2026-03-15T02:14:05Z", "source": "core-rtr-01", "severity": "critical", "message": "OSPF adjacency lost with core-rtr-02 on interface GigabitEthernet0/0/0", "metric": "ospf_neighbor_state", "value": "down"}},
    {{"alert_id": "ex1-003", "timestamp": "2026-03-15T02:14:10Z", "source": "monitoring-srv", "severity": "critical", "message": "Host core-rtr-01 unreachable via SNMP", "metric": "host_reachability", "value": "unreachable"}},
    {{"alert_id": "ex1-004", "timestamp": "2026-03-15T02:14:15Z", "source": "core-rtr-02", "severity": "warning", "message": "Routing table reconvergence in progress, 847 prefixes affected", "metric": "route_count_delta", "value": "-847"}},
    {{"alert_id": "ex1-005", "timestamp": "2026-03-15T02:14:30Z", "source": "app-lb-01", "severity": "critical", "message": "Backend pool health check failures: 12/20 backends unreachable", "metric": "healthy_backends", "value": "8"}},
    {{"alert_id": "ex1-006", "timestamp": "2026-03-15T02:15:00Z", "source": "dns-srv-01", "severity": "warning", "message": "DNS resolution latency spike to 2400ms for internal zones", "metric": "dns_latency_ms", "value": "2400"}}
]
```

**Expected Output:**
```json
{{
    "reasoning": {{
        "timeline_analysis": "The incident begins at 02:14:00Z with BGP session loss on core-rtr-01, followed within 5 seconds by OSPF adjacency loss. By 02:14:10Z, core-rtr-01 becomes SNMP-unreachable, suggesting a complete device failure rather than a protocol-specific issue. core-rtr-02 shows routing reconvergence at 02:14:15Z (expected behavior when losing an OSPF neighbor). Downstream impacts follow: load balancer health check failures at 02:14:30Z and DNS latency at 02:15:00Z. The cascade pattern indicates core-rtr-01 is the epicenter.",
        "root_cause_analysis": "The simultaneous loss of BGP, OSPF, and SNMP connectivity on core-rtr-01 points to a complete device failure (hardware crash, power loss, or software crash). A single protocol failure would not cause all three to drop simultaneously. The device likely experienced a line card failure, control plane crash, or power supply failure.",
        "impact_analysis": "This is a core router failure affecting the primary network path. 847 routing prefixes are reconverging, meaning traffic to those destinations is disrupted or taking suboptimal paths. 60% of load balancer backends (12/20) are unreachable, indicating significant application impact. DNS latency has spiked to 2400ms (normal <10ms), affecting all services relying on internal DNS resolution. This impacts multiple customer-facing services."
    }},
    "root_cause": "Complete failure of core-rtr-01, likely due to hardware crash or power supply failure, causing loss of all routing adjacencies and downstream service disruption",
    "priority": "P1",
    "priority_justification": "Core router failure causing 60% backend unreachability, major routing reconvergence (847 prefixes), and DNS degradation qualifies as P1-Critical due to widespread customer-facing impact and loss of network redundancy",
    "impact_summary": "Core network infrastructure failure affecting routing for 847 prefixes, 60% of application backends, and internal DNS resolution across the data center",
    "affected_services": ["core-rtr-01", "core-rtr-02 (reconverging)", "app-lb-01 backends", "dns-srv-01", "BGP upstream AS65001"],
    "incident_summary": "Core router core-rtr-01 experienced a complete failure at 02:14:00Z, losing all BGP and OSPF adjacencies simultaneously. The failure caused routing reconvergence affecting 847 prefixes and rendered 60% of application backends unreachable through the load balancer. DNS resolution latency spiked to 2400ms, degrading all dependent services. Immediate hardware investigation and traffic rerouting through core-rtr-02 is required.",
    "remediation_steps": [
        "Step 1: Verify physical status of core-rtr-01 — check power LEDs, console access, and out-of-band management (iLO/CIMC)",
        "Step 2: Confirm core-rtr-02 has fully reconverged and is carrying traffic for the affected 847 prefixes",
        "Step 3: Contact upstream ISP NOC to inform them of BGP session loss on AS65001 and request traffic rerouting if needed",
        "Step 4: Monitor app-lb-01 backend health — backends should recover as routing converges through core-rtr-02",
        "Step 5: If core-rtr-01 cannot be recovered within 15 minutes, initiate hardware RMA and escalate to network engineering",
        "Step 6: Send executive notification per P1 incident procedure"
    ],
    "confidence_score": 0.92,
    "escalation_needed": true,
    "escalation_reason": "Core infrastructure failure with customer-facing impact requires network engineering and executive notification",
    "additional_data_needed": ["core-rtr-01 console/crash logs", "power supply status via out-of-band management", "ISP status page for AS65001"]
}}
```

---

### Example 2: High CPU on Single Server → P3-Medium

**Input Alerts:**
```json
[
    {{"alert_id": "ex2-001", "timestamp": "2026-03-15T10:30:00Z", "source": "web-srv-04", "severity": "warning", "message": "CPU utilization above 85% for 10 minutes", "metric": "cpu_percent", "value": "87.3"}},
    {{"alert_id": "ex2-002", "timestamp": "2026-03-15T10:35:00Z", "source": "web-srv-04", "severity": "warning", "message": "Process java (PID 4521) consuming 72% CPU", "metric": "process_cpu_percent", "value": "72.1"}},
    {{"alert_id": "ex2-003", "timestamp": "2026-03-15T10:36:00Z", "source": "web-srv-04", "severity": "info", "message": "Memory utilization at 68%, within normal range", "metric": "memory_percent", "value": "68.0"}},
    {{"alert_id": "ex2-004", "timestamp": "2026-03-15T10:40:00Z", "source": "app-lb-01", "severity": "info", "message": "web-srv-04 response time increased to 450ms (baseline: 120ms)", "metric": "response_time_ms", "value": "450"}}
]
```

**Expected Output:**
```json
{{
    "reasoning": {{
        "timeline_analysis": "CPU alert fired at 10:30:00Z after 10 minutes of sustained high usage (started ~10:20:00Z). By 10:35:00Z, the offending process is identified as java PID 4521 consuming 72% CPU. Memory is normal at 68%, ruling out memory pressure as a contributing factor. Response time degradation detected at 10:40:00Z (3.75x baseline), but the server remains in the load balancer pool and responsive.",
        "root_cause_analysis": "A single Java process (PID 4521) is consuming excessive CPU on web-srv-04. This is likely due to a GC storm, thread deadlock causing spin-wait, an inefficient query or computation, or a memory leak approaching GC thrashing. Since memory is at 68% (not critical), a full GC storm is less likely. The issue appears isolated to this one server.",
        "impact_analysis": "Impact is limited to a single server (web-srv-04) in the web pool. The load balancer is still routing traffic to this server, but with 3.75x response time increase. Assuming a pool of ~20 servers, the overall user impact is approximately 5% of requests experiencing higher latency. No other servers are affected, and redundancy is intact."
    }},
    "root_cause": "Java process PID 4521 on web-srv-04 experiencing excessive CPU consumption (72%), likely due to application-level issue such as runaway thread or inefficient computation",
    "priority": "P3",
    "priority_justification": "Single server degradation in a redundant pool with no service outage. Response time is elevated but service remains available. Redundancy is intact with other pool members healthy. Can be investigated during business hours.",
    "impact_summary": "Single web server (web-srv-04) experiencing CPU pressure causing 3.75x response time increase, affecting approximately 5% of requests in the load balancer pool",
    "affected_services": ["web-srv-04", "app-lb-01 (degraded backend)"],
    "incident_summary": "Web server web-srv-04 is experiencing high CPU utilization (87.3%) driven by a Java process (PID 4521) consuming 72% CPU since approximately 10:20:00Z. Response times have increased from 120ms to 450ms for requests routed to this server. The impact is contained to a single server in the pool, with memory utilization and other pool members remaining normal.",
    "remediation_steps": [
        "Step 1: Temporarily remove web-srv-04 from the app-lb-01 load balancer pool to stop routing user traffic to it",
        "Step 2: Capture a thread dump of the Java process (PID 4521) using 'jstack 4521' for analysis",
        "Step 3: Check application logs on web-srv-04 for errors, stuck requests, or unusual activity",
        "Step 4: If the issue persists, restart the Java application service on web-srv-04",
        "Step 5: After recovery, re-add web-srv-04 to the load balancer pool and monitor for recurrence"
    ],
    "confidence_score": 0.88,
    "escalation_needed": false,
    "escalation_reason": "",
    "additional_data_needed": ["Java application logs from web-srv-04", "Thread dump of PID 4521", "Recent deployment history for the application"]
}}
```

---

### Example 3: Certificate Expiry Cascade → P2-High

**Input Alerts:**
```json
[
    {{"alert_id": "ex3-001", "timestamp": "2026-03-15T06:00:00Z", "source": "cert-monitor", "severity": "critical", "message": "TLS certificate for *.api.example.com expired at 2026-03-15T05:59:59Z", "metric": "cert_days_remaining", "value": "0"}},
    {{"alert_id": "ex3-002", "timestamp": "2026-03-15T06:00:30Z", "source": "api-gw-01", "severity": "critical", "message": "TLS handshake failures spiking: 1247 failures in last 60 seconds", "metric": "tls_handshake_errors", "value": "1247"}},
    {{"alert_id": "ex3-003", "timestamp": "2026-03-15T06:01:00Z", "source": "api-gw-02", "severity": "critical", "message": "TLS handshake failures spiking: 983 failures in last 60 seconds", "metric": "tls_handshake_errors", "value": "983"}},
    {{"alert_id": "ex3-004", "timestamp": "2026-03-15T06:02:00Z", "source": "mobile-app-backend", "severity": "warning", "message": "HTTP 502 error rate at 34% for /api/v2/* endpoints", "metric": "error_rate_percent", "value": "34"}},
    {{"alert_id": "ex3-005", "timestamp": "2026-03-15T06:03:00Z", "source": "partner-integration-srv", "severity": "warning", "message": "Outbound API calls to api.example.com failing with SSL_ERROR_EXPIRED_CERT_KEY_EXCHANGE", "metric": "api_call_failure_rate", "value": "100"}}
]
```

**Expected Output:**
```json
{{
    "reasoning": {{
        "timeline_analysis": "At 06:00:00Z, the TLS certificate for *.api.example.com expired (it was valid until 05:59:59Z). Within 30 seconds, both API gateways (api-gw-01 and api-gw-02) began reporting TLS handshake failures — 1247 and 983 respectively. By 06:02:00Z, downstream services show impact: mobile-app-backend reports 34% HTTP 502 error rate, and by 06:03:00Z, partner integrations are 100% failing with explicit SSL certificate error messages. The cascade follows the expected pattern of certificate expiry → TLS failures → HTTP errors → service degradation.",
        "root_cause_analysis": "The wildcard TLS certificate for *.api.example.com expired exactly at 2026-03-15T05:59:59Z and was not renewed in time. This is a certificate lifecycle management failure — the cert was likely not enrolled in auto-renewal, or the renewal process failed silently. All services using this certificate are now unable to complete TLS handshakes with clients that properly validate certificates.",
        "impact_analysis": "All API endpoints under *.api.example.com are affected, including both API gateways. The mobile application backend is experiencing 34% error rate (clients with strict cert validation are failing, while some may be using cached sessions or have lax validation). Partner integrations are 100% down as they properly validate certificates. This is a customer-facing and partner-facing outage affecting all API consumers."
    }},
    "root_cause": "Wildcard TLS certificate for *.api.example.com expired at 2026-03-15T05:59:59Z due to certificate lifecycle management failure, causing TLS handshake failures across all API endpoints",
    "priority": "P2",
    "priority_justification": "While this is a significant outage affecting API consumers and partners (34% mobile error rate, 100% partner failure), it has a clear and known fix (certificate renewal). P2-High rather than P1-Critical because: (1) the fix is straightforward and quick once a new cert is deployed, (2) not all traffic is failing (66% of mobile traffic still succeeds), and (3) this is not a data loss or security breach scenario. However, if partner SLAs are at risk, this should be elevated to P1.",
    "impact_summary": "API service disruption affecting all *.api.example.com endpoints with 34% mobile backend error rate and 100% partner integration failure due to expired TLS certificate",
    "affected_services": ["*.api.example.com (wildcard cert)", "api-gw-01", "api-gw-02", "mobile-app-backend", "partner-integration-srv"],
    "incident_summary": "The wildcard TLS certificate for *.api.example.com expired at 06:00:00Z on 2026-03-15, immediately causing TLS handshake failures across both API gateways (2,230+ failures in the first minute). The mobile app backend is experiencing a 34% error rate on /api/v2/* endpoints, and all partner integrations are completely failing with SSL certificate validation errors. This is a certificate lifecycle management failure requiring immediate certificate renewal and deployment to both API gateways.",
    "remediation_steps": [
        "Step 1: Obtain a renewed wildcard certificate for *.api.example.com — check if auto-renewal generated one that failed to deploy, or issue an emergency certificate via your CA (e.g., Let's Encrypt, DigiCert)",
        "Step 2: Deploy the renewed certificate to api-gw-01 and api-gw-02 simultaneously, then reload the TLS configuration (e.g., 'nginx -s reload' or equivalent)",
        "Step 3: Verify TLS handshakes are succeeding by testing with 'openssl s_client -connect api.example.com:443' from an external host",
        "Step 4: Monitor mobile-app-backend and partner-integration-srv error rates to confirm recovery",
        "Step 5: Notify affected partners that the certificate has been renewed and services should be restored",
        "Step 6: Post-incident: audit certificate management process, ensure auto-renewal is configured and monitored with 30-day advance warning alerts"
    ],
    "confidence_score": 0.97,
    "escalation_needed": true,
    "escalation_reason": "Partner-facing outage with potential SLA implications; requires immediate certificate renewal which may need access credentials held by the security or platform team",
    "additional_data_needed": ["Certificate auto-renewal system logs", "CA account status and certificate inventory"]
}}
```
"""


# =============================================================================
# COMPARISON PROMPT - So sánh hai cụm để quyết định hợp nhất
# Compares two clusters to determine if they should be merged
# =============================================================================

COMPARISON_PROMPT: str = """## Task: Determine Whether Two Alert Clusters Should Be Merged

You are given two alert clusters. Analyze them to determine if they represent the \
same underlying incident and should be merged into a single cluster.

### Evaluation Criteria:
1. **Temporal Correlation**: Are the clusters overlapping in time or closely sequential?
2. **Infrastructure Dependency**: Do the affected hosts/services share common infrastructure \
(same rack, network segment, application stack, dependency chain)?
3. **Causal Relationship**: Could one cluster be the cause or consequence of the other?
4. **Common Root Cause**: Do both clusters plausibly stem from the same root cause?
5. **Scope Similarity**: Are the affected services/systems related?

### Cluster A:
```json
{cluster_a_json}
```

### Cluster B:
```json
{cluster_b_json}
```

### Cluster A Metadata:
- Cluster ID: {cluster_a_id}
- Number of alerts: {cluster_a_count}
- Time range: {cluster_a_time_range}

### Cluster B Metadata:
- Cluster ID: {cluster_b_id}
- Number of alerts: {cluster_b_count}
- Time range: {cluster_b_time_range}

---

## IMPORTANT CONSTRAINTS:
- Only reference information provided in the clusters above. Do NOT fabricate any data.
- Consider that separate but concurrent incidents DO occur — do not force a merge if the \
evidence is weak.
- A merge should only be recommended when there is strong evidence of a shared root cause \
or direct causal chain.

## Required Output Format (JSON):
```json
{{
    "should_merge": true,
    "confidence": 0.85,
    "reasoning": {{
        "temporal_analysis": "Analysis of time correlation between clusters...",
        "infrastructure_analysis": "Analysis of shared infrastructure dependencies...",
        "causal_analysis": "Analysis of potential cause-effect relationship...",
        "root_cause_hypothesis": "Hypothesized shared root cause if applicable..."
    }},
    "merge_justification": "Clear explanation of why these clusters should or should not be merged",
    "suggested_primary_cluster": "cluster_a|cluster_b",
    "combined_root_cause": "If merging, what is the unified root cause?"
}}
```
"""


# =============================================================================
# BATCH TRIAGE PROMPT - Phân loại hàng loạt cho bàn giao NOC
# Produces a prioritized incident list from multiple cluster summaries
# =============================================================================

BATCH_TRIAGE_PROMPT: str = """## Task: Prioritized Incident Triage for NOC Handoff

You are given summaries of multiple active incident clusters. Your job is to produce a \
prioritized triage report for the incoming NOC shift.

### Requirements:
1. **Rank** all incidents by priority and business impact (most critical first)
2. **Identify dependencies** between incidents (one incident may be causing another)
3. **Recommend staffing**: which incidents need immediate attention, which can wait
4. **Provide a situation summary**: 2-3 paragraph overview of the current operational state
5. **Flag escalations**: identify any incidents requiring management notification

### Active Incident Summaries:
```json
{incidents_json}
```

### Current Context:
- Current time: {current_time}
- Active NOC staff: {staff_count}
- Ongoing maintenance windows: {maintenance_windows}

---

## IMPORTANT CONSTRAINTS:
- Only reference information provided in the incident summaries above. Do NOT fabricate data.
- Priority ranking must consider both severity and business impact.
- Be realistic about what {staff_count} NOC staff can handle concurrently.
- Flag any incidents that appear to be related or have dependency chains.

## Required Output Format (JSON):
```json
{{
    "overall_situation_summary": "2-3 paragraph overview of the current operational state...",
    "prioritized_incidents": [
        {{
            "rank": 1,
            "incident_id": "cluster_id",
            "priority": "P1",
            "title": "Brief incident title",
            "why_this_rank": "Justification for this ranking position",
            "assigned_staff_recommendation": 2,
            "immediate_actions": ["Action 1", "Action 2"],
            "estimated_resolution_time": "30 minutes",
            "dependency_links": ["Related cluster IDs if any"]
        }}
    ],
    "escalation_recommendations": [
        {{
            "incident_id": "cluster_id",
            "escalation_target": "Network Engineering Manager / VP of Engineering / etc.",
            "reason": "Why this needs escalation",
            "urgency": "immediate | within_1_hour | next_business_day"
        }}
    ],
    "staff_allocation_plan": {{
        "summary": "How to distribute the {staff_count} staff across incidents",
        "assignments": [
            {{
                "incident_id": "cluster_id",
                "staff_count": 2,
                "rationale": "Why this many staff"
            }}
        ]
    }},
    "cross_incident_observations": "Any patterns or relationships noticed across incidents",
    "recommended_communications": [
        {{
            "audience": "customers | partners | management | engineering",
            "message_summary": "What to communicate",
            "urgency": "immediate | within_1_hour | informational"
        }}
    ]
}}
```
"""


# =============================================================================
# Helper: Build full prompt with few-shot examples
# Trợ giúp: Xây dựng prompt đầy đủ với ví dụ few-shot
# =============================================================================

def build_analysis_prompt(
    alerts_json: str,
    cluster_id: str,
    alert_count: int,
    time_span: str,
    unique_sources: str,
    include_few_shot: bool = True,
) -> str:
    """
    Xây dựng prompt phân tích đầy đủ với các ví dụ few-shot tùy chọn.
    Build a complete analysis prompt with optional few-shot examples.

    Args:
        alerts_json: JSON string of the alert cluster data.
        cluster_id: Unique identifier for the cluster.
        alert_count: Number of alerts in the cluster.
        time_span: Human-readable time span of the cluster.
        unique_sources: Comma-separated list of unique alert sources.
        include_few_shot: Whether to include few-shot examples (default True).

    Returns:
        Fully formatted prompt string ready to send to the LLM.
    """
    parts: list[str] = []

    if include_few_shot:
        parts.append(FEW_SHOT_EXAMPLES)
        parts.append("\n---\n\nNow analyze the following NEW cluster:\n")

    formatted_prompt = CLUSTERING_ANALYSIS_PROMPT.format(
        alerts_json=alerts_json,
        cluster_id=cluster_id,
        alert_count=alert_count,
        time_span=time_span,
        unique_sources=unique_sources,
    )
    parts.append(formatted_prompt)

    return "\n".join(parts)


def build_comparison_prompt(
    cluster_a_json: str,
    cluster_b_json: str,
    cluster_a_id: str,
    cluster_b_id: str,
    cluster_a_count: int,
    cluster_b_count: int,
    cluster_a_time_range: str,
    cluster_b_time_range: str,
) -> str:
    """
    Xây dựng prompt so sánh hai cụm.
    Build a comparison prompt for two clusters.

    Args:
        cluster_a_json: JSON string of cluster A alerts.
        cluster_b_json: JSON string of cluster B alerts.
        cluster_a_id: Cluster A identifier.
        cluster_b_id: Cluster B identifier.
        cluster_a_count: Number of alerts in cluster A.
        cluster_b_count: Number of alerts in cluster B.
        cluster_a_time_range: Time range string for cluster A.
        cluster_b_time_range: Time range string for cluster B.

    Returns:
        Fully formatted comparison prompt string.
    """
    return COMPARISON_PROMPT.format(
        cluster_a_json=cluster_a_json,
        cluster_b_json=cluster_b_json,
        cluster_a_id=cluster_a_id,
        cluster_b_id=cluster_b_id,
        cluster_a_count=cluster_a_count,
        cluster_b_count=cluster_b_count,
        cluster_a_time_range=cluster_a_time_range,
        cluster_b_time_range=cluster_b_time_range,
    )


def build_batch_triage_prompt(
    incidents_json: str,
    current_time: str,
    staff_count: int,
    maintenance_windows: str = "None",
) -> str:
    """
    Xây dựng prompt phân loại hàng loạt cho bàn giao NOC.
    Build a batch triage prompt for NOC handoff.

    Args:
        incidents_json: JSON string of incident summaries.
        current_time: Current timestamp string.
        staff_count: Number of active NOC staff.
        maintenance_windows: Description of ongoing maintenance windows.

    Returns:
        Fully formatted batch triage prompt string.
    """
    return BATCH_TRIAGE_PROMPT.format(
        incidents_json=incidents_json,
        current_time=current_time,
        staff_count=staff_count,
        maintenance_windows=maintenance_windows,
    )
