# -*- coding: utf-8 -*-
"""
Fault Scenarios Module - Định nghĩa các kịch bản sự cố mạng
Defines realistic fault injection scenarios that simulate real-world network incidents.

Each scenario specifies:
- Root cause alert (nguyên nhân gốc)
- Cascade alerts (cảnh báo lan truyền)
- Timing patterns (mẫu thời gian)
- Severity levels (mức độ nghiêm trọng)
- Affected infrastructure (hạ tầng bị ảnh hưởng)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ===========================================================================
#  Network Topology - Mô phỏng topo mạng thực tế
# ===========================================================================

NETWORK_TOPOLOGY: Dict[str, Dict] = {
    # ---- Core Routers (Bộ định tuyến lõi) ----
    "routers": {
        "core-router-01": {
            "role": "core",
            "rack": "rack-A1",
            "region": "dc-east",
            "interfaces": ["Gi0/0/0", "Gi0/0/1", "Gi0/0/2", "Gi0/0/3"],
            "services": ["bgp", "ospf", "mpls"],
            "uplinks": ["isp-border-01"],
        },
        "core-router-02": {
            "role": "core",
            "rack": "rack-A2",
            "region": "dc-east",
            "interfaces": ["Gi0/0/0", "Gi0/0/1", "Gi0/0/2"],
            "services": ["bgp", "ospf", "mpls"],
            "uplinks": ["isp-border-02"],
        },
        "edge-router-01": {
            "role": "edge",
            "rack": "rack-B1",
            "region": "dc-east",
            "interfaces": ["Gi0/0/0", "Gi0/0/1"],
            "services": ["bgp", "nat"],
            "uplinks": ["core-router-01"],
        },
        "edge-router-02": {
            "role": "edge",
            "rack": "rack-B2",
            "region": "dc-west",
            "interfaces": ["Gi0/0/0", "Gi0/0/1"],
            "services": ["bgp", "nat"],
            "uplinks": ["core-router-02"],
        },
    },
    # ---- Switches (Bộ chuyển mạch) ----
    "switches": {
        "switch-01": {
            "role": "distribution",
            "rack": "rack-A1",
            "region": "dc-east",
            "ports": 48,
            "uplink_to": "core-router-01",
        },
        "switch-02": {
            "role": "distribution",
            "rack": "rack-A2",
            "region": "dc-east",
            "ports": 48,
            "uplink_to": "core-router-01",
        },
        "switch-03": {
            "role": "access",
            "rack": "rack-B1",
            "region": "dc-east",
            "ports": 24,
            "uplink_to": "switch-01",
        },
        "switch-04": {
            "role": "access",
            "rack": "rack-B2",
            "region": "dc-west",
            "ports": 24,
            "uplink_to": "switch-02",
        },
    },
    # ---- Servers (Máy chủ) ----
    "servers": {
        "web-server-01": {
            "role": "web",
            "rack": "rack-B1",
            "region": "dc-east",
            "services": ["nginx", "app-frontend"],
            "connected_to": "switch-03",
        },
        "web-server-02": {
            "role": "web",
            "rack": "rack-B1",
            "region": "dc-east",
            "services": ["nginx", "app-frontend"],
            "connected_to": "switch-03",
        },
        "app-server-01": {
            "role": "application",
            "rack": "rack-B1",
            "region": "dc-east",
            "services": ["api-gateway", "order-service"],
            "connected_to": "switch-03",
        },
        "app-server-02": {
            "role": "application",
            "rack": "rack-B2",
            "region": "dc-west",
            "services": ["api-gateway", "payment-service"],
            "connected_to": "switch-04",
        },
        "db-server-01": {
            "role": "database",
            "rack": "rack-A2",
            "region": "dc-east",
            "services": ["postgresql", "redis"],
            "connected_to": "switch-02",
        },
        "db-server-02": {
            "role": "database",
            "rack": "rack-A2",
            "region": "dc-east",
            "services": ["postgresql-replica"],
            "connected_to": "switch-02",
        },
        "dns-server-01": {
            "role": "dns",
            "rack": "rack-A1",
            "region": "dc-east",
            "services": ["coredns", "bind"],
            "connected_to": "switch-01",
        },
        "dns-server-02": {
            "role": "dns",
            "rack": "rack-A2",
            "region": "dc-east",
            "services": ["coredns"],
            "connected_to": "switch-02",
        },
        "log-server-01": {
            "role": "logging",
            "rack": "rack-B2",
            "region": "dc-west",
            "services": ["elasticsearch", "fluentd", "kibana"],
            "connected_to": "switch-04",
        },
        "monitor-server-01": {
            "role": "monitoring",
            "rack": "rack-A1",
            "region": "dc-east",
            "services": ["prometheus", "grafana", "alertmanager"],
            "connected_to": "switch-01",
        },
        "lb-server-01": {
            "role": "load_balancer",
            "rack": "rack-B1",
            "region": "dc-east",
            "services": ["haproxy"],
            "connected_to": "switch-03",
        },
        "ntp-server-01": {
            "role": "ntp",
            "rack": "rack-A1",
            "region": "dc-east",
            "services": ["chrony"],
            "connected_to": "switch-01",
        },
    },
    # ---- ISP Border Devices ----
    "border": {
        "isp-border-01": {
            "role": "border",
            "rack": "rack-A1",
            "region": "dc-east",
            "provider": "ISP-A",
        },
        "isp-border-02": {
            "role": "border",
            "rack": "rack-A2",
            "region": "dc-east",
            "provider": "ISP-B",
        },
    },
}


# ===========================================================================
#  Data Classes - Cấu trúc dữ liệu cho kịch bản lỗi
# ===========================================================================

@dataclass
class CascadeAlert:
    """Một cảnh báo trong chuỗi lan truyền (cascade chain)."""

    alert_name: str                     # Tên cảnh báo, vd: "LinkDown"
    severity: str                       # critical / warning / info
    instance: str                       # Thiết bị bị ảnh hưởng
    source: str                         # Nguồn giám sát
    description: str                    # Mô tả chi tiết
    labels: Dict[str, str] = field(default_factory=dict)
    delay_seconds_min: float = 0.0      # Độ trễ tối thiểu tính từ root cause (giây)
    delay_seconds_max: float = 0.0      # Độ trễ tối đa tính từ root cause (giây)
    is_root_cause: bool = False         # Có phải nguyên nhân gốc?
    repeat_count: int = 1               # Số lần lặp lại (mô phỏng flapping, retries)
    repeat_interval_sec: float = 0.0    # Khoảng cách giữa các lần lặp (giây)
    status: str = "firing"              # firing / resolved


@dataclass
class FaultScenario:
    """Kịch bản sự cố mạng hoàn chỉnh."""

    name: str                           # Tên kịch bản
    description: str                    # Mô tả kịch bản
    incident_id_prefix: str             # Tiền tố ID sự cố
    root_cause: CascadeAlert            # Cảnh báo nguyên nhân gốc
    cascade_alerts: List[CascadeAlert]  # Danh sách cảnh báo lan truyền
    expected_total_min: int             # Số cảnh báo tối thiểu dự kiến
    expected_total_max: int             # Số cảnh báo tối đa dự kiến
    duration_minutes: float = 15.0      # Thời lượng sự cố (phút)
    tags: List[str] = field(default_factory=list)


# ===========================================================================
#  Helper - Lấy thông tin topology cho labels
# ===========================================================================

def _topo_labels(instance: str) -> Dict[str, str]:
    """Trích xuất labels từ topology cho một thiết bị.
    Extract labels from topology for a device instance.
    """
    for category, devices in NETWORK_TOPOLOGY.items():
        if instance in devices:
            info = devices[instance]
            return {
                "region": info.get("region", "unknown"),
                "rack": info.get("rack", "unknown"),
                "role": info.get("role", category.rstrip("s")),
            }
    return {"region": "unknown", "rack": "unknown", "role": "unknown"}


# ===========================================================================
#  Scenario 1: Core Router Link Down
#  Kịch bản 1: Sập liên kết bộ định tuyến lõi
# ===========================================================================

_scenario_core_router_link_down = FaultScenario(
    name="Core Router Link Down",
    description=(
        "Main uplink on core-router-01 fails. BGP sessions drop, OSPF adjacencies "
        "break, and all services behind the router lose external connectivity. "
        "Cascading failures across switches and dependent servers."
    ),
    incident_id_prefix="INC-CORE-LINK",
    expected_total_min=30,
    expected_total_max=50,
    duration_minutes=20.0,
    tags=["network", "routing", "critical"],
    root_cause=CascadeAlert(
        alert_name="LinkDown",
        severity="critical",
        instance="core-router-01",
        source="snmp_trap",
        description="Interface Gi0/0/0 on core-router-01 is DOWN - uplink to isp-border-01 lost",
        labels={**_topo_labels("core-router-01"), "interface": "Gi0/0/0", "service": "uplink"},
        is_root_cause=True,
    ),
    cascade_alerts=[
        # BGP neighbor down — tức thì hoặc rất nhanh
        CascadeAlert(
            alert_name="BGPNeighborDown",
            severity="critical",
            instance="core-router-01",
            source="snmp_trap",
            description="BGP session with isp-border-01 (AS 65001) is DOWN",
            labels={**_topo_labels("core-router-01"), "bgp_peer": "isp-border-01", "asn": "65001"},
            delay_seconds_min=1, delay_seconds_max=5,
        ),
        CascadeAlert(
            alert_name="BGPNeighborDown",
            severity="critical",
            instance="isp-border-01",
            source="snmp_trap",
            description="BGP session with core-router-01 (AS 65000) is DOWN",
            labels={**_topo_labels("isp-border-01"), "bgp_peer": "core-router-01", "asn": "65000"},
            delay_seconds_min=2, delay_seconds_max=8,
        ),
        # OSPF adjacency loss
        CascadeAlert(
            alert_name="OSPFNeighborLost",
            severity="critical",
            instance="core-router-01",
            source="syslog",
            description="OSPF adjacency lost with edge-router-01 on Gi0/0/1",
            labels={**_topo_labels("core-router-01"), "ospf_area": "0", "neighbor": "edge-router-01"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="OSPFNeighborLost",
            severity="warning",
            instance="edge-router-01",
            source="syslog",
            description="OSPF adjacency lost with core-router-01",
            labels={**_topo_labels("edge-router-01"), "ospf_area": "0", "neighbor": "core-router-01"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
        # Routing table changes
        CascadeAlert(
            alert_name="RoutingTableChange",
            severity="warning",
            instance="core-router-01",
            source="syslog",
            description="Multiple routes withdrawn from routing table - 1200 prefixes affected",
            labels={**_topo_labels("core-router-01"), "prefixes_affected": "1200"},
            delay_seconds_min=5, delay_seconds_max=20,
        ),
        CascadeAlert(
            alert_name="RoutingTableChange",
            severity="warning",
            instance="edge-router-01",
            source="syslog",
            description="Default route via core-router-01 withdrawn",
            labels={**_topo_labels("edge-router-01"), "route": "0.0.0.0/0"},
            delay_seconds_min=8, delay_seconds_max=25,
        ),
        CascadeAlert(
            alert_name="RoutingTableChange",
            severity="warning",
            instance="core-router-02",
            source="syslog",
            description="Traffic rerouted through backup path - convergence in progress",
            labels={**_topo_labels("core-router-02"), "event": "convergence"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        # Switch connectivity issues
        CascadeAlert(
            alert_name="UplinkDown",
            severity="critical",
            instance="switch-01",
            source="snmp_trap",
            description="Uplink to core-router-01 port Gi0/0/2 is DOWN",
            labels={**_topo_labels("switch-01"), "interface": "uplink0"},
            delay_seconds_min=2, delay_seconds_max=10,
        ),
        CascadeAlert(
            alert_name="UplinkDown",
            severity="critical",
            instance="switch-02",
            source="snmp_trap",
            description="Uplink to core-router-01 port Gi0/0/3 is DOWN",
            labels={**_topo_labels("switch-02"), "interface": "uplink0"},
            delay_seconds_min=2, delay_seconds_max=10,
        ),
        # Servers lose connectivity
        CascadeAlert(
            alert_name="HostUnreachable",
            severity="critical",
            instance="web-server-01",
            source="prometheus",
            description="web-server-01 unreachable from monitoring - ICMP ping timeout",
            labels={**_topo_labels("web-server-01"), "service": "icmp"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        CascadeAlert(
            alert_name="HostUnreachable",
            severity="critical",
            instance="web-server-02",
            source="prometheus",
            description="web-server-02 unreachable from monitoring - ICMP ping timeout",
            labels={**_topo_labels("web-server-02"), "service": "icmp"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="web-server-01",
            source="prometheus",
            description="HTTP health check failed for app-frontend on web-server-01",
            labels={**_topo_labels("web-server-01"), "service": "app-frontend", "port": "443"},
            delay_seconds_min=30, delay_seconds_max=90,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="web-server-02",
            source="prometheus",
            description="HTTP health check failed for app-frontend on web-server-02",
            labels={**_topo_labels("web-server-02"), "service": "app-frontend", "port": "443"},
            delay_seconds_min=30, delay_seconds_max=90,
        ),
        CascadeAlert(
            alert_name="HighPacketLoss",
            severity="warning",
            instance="core-router-01",
            source="prometheus",
            description="Packet loss on Gi0/0/1 reached 45% - failover path congested",
            labels={**_topo_labels("core-router-01"), "interface": "Gi0/0/1", "loss_pct": "45"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="HighLatency",
            severity="warning",
            instance="edge-router-01",
            source="prometheus",
            description="RTT to upstream peers exceeded 200ms",
            labels={**_topo_labels("edge-router-01"), "rtt_ms": "200"},
            delay_seconds_min=25, delay_seconds_max=70,
        ),
        # Load balancer detects backends down
        CascadeAlert(
            alert_name="BackendDown",
            severity="critical",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy: 2/2 backends for app-frontend marked DOWN",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy", "backend": "app-frontend"},
            delay_seconds_min=35, delay_seconds_max=100,
        ),
        # DNS affected
        CascadeAlert(
            alert_name="HostUnreachable",
            severity="critical",
            instance="dns-server-01",
            source="prometheus",
            description="dns-server-01 unreachable from edge-router-01",
            labels={**_topo_labels("dns-server-01"), "service": "dns"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="DNSResolutionSlow",
            severity="warning",
            instance="dns-server-02",
            source="prometheus",
            description="DNS resolution latency increased to 2500ms on dns-server-02",
            labels={**_topo_labels("dns-server-02"), "latency_ms": "2500"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        # Monitoring flap
        CascadeAlert(
            alert_name="HighCPU",
            severity="warning",
            instance="core-router-01",
            source="snmp_trap",
            description="CPU utilisation on core-router-01 at 92% - route recomputation",
            labels={**_topo_labels("core-router-01"), "cpu_pct": "92"},
            delay_seconds_min=10, delay_seconds_max=35,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="warning",
            instance="core-router-02",
            source="snmp_trap",
            description="CPU utilisation on core-router-02 at 78% - handling rerouted traffic",
            labels={**_topo_labels("core-router-02"), "cpu_pct": "78"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        # App-level cascade
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="order-service health check failed on app-server-01",
            labels={**_topo_labels("app-server-01"), "service": "order-service"},
            delay_seconds_min=40, delay_seconds_max=120,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="payment-service health check failed on app-server-02",
            labels={**_topo_labels("app-server-02"), "service": "payment-service"},
            delay_seconds_min=40, delay_seconds_max=120,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy 5xx error rate exceeded 80% for app-frontend",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy", "error_rate": "80"},
            delay_seconds_min=50, delay_seconds_max=130,
        ),
        # Database connectivity
        CascadeAlert(
            alert_name="ConnectionTimeout",
            severity="warning",
            instance="db-server-01",
            source="prometheus",
            description="PostgreSQL connection pool exhausted - upstream network unreachable",
            labels={**_topo_labels("db-server-01"), "service": "postgresql"},
            delay_seconds_min=45, delay_seconds_max=120,
        ),
        # Repeated interface flap alerts during recovery attempts
        CascadeAlert(
            alert_name="InterfaceFlap",
            severity="warning",
            instance="core-router-01",
            source="snmp_trap",
            description="Interface Gi0/0/0 flapping - link state toggling",
            labels={**_topo_labels("core-router-01"), "interface": "Gi0/0/0"},
            delay_seconds_min=60, delay_seconds_max=300,
            repeat_count=5,
            repeat_interval_sec=30.0,
        ),
    ],
)


# ===========================================================================
#  Scenario 2: DDoS / Traffic Flood
#  Kịch bản 2: Tấn công DDoS / Lũ lưu lượng
# ===========================================================================

_scenario_ddos_flood = FaultScenario(
    name="DDoS Traffic Flood",
    description=(
        "Volumetric DDoS attack targeting the edge routers. Traffic spikes cause "
        "CPU, memory, and bandwidth exhaustion across multiple network devices."
    ),
    incident_id_prefix="INC-DDOS",
    expected_total_min=20,
    expected_total_max=30,
    duration_minutes=30.0,
    tags=["security", "network", "ddos"],
    root_cause=CascadeAlert(
        alert_name="TrafficAnomaly",
        severity="critical",
        instance="edge-router-01",
        source="netflow",
        description="Anomalous inbound traffic spike detected: 12 Gbps (baseline 500 Mbps) - potential DDoS",
        labels={**_topo_labels("edge-router-01"), "traffic_gbps": "12", "baseline_mbps": "500", "service": "netflow"},
        is_root_cause=True,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="HighBandwidth",
            severity="critical",
            instance="edge-router-01",
            source="snmp_trap",
            description="Interface Gi0/0/0 bandwidth utilisation at 98% - near line rate",
            labels={**_topo_labels("edge-router-01"), "interface": "Gi0/0/0", "bw_pct": "98"},
            delay_seconds_min=2, delay_seconds_max=10,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="critical",
            instance="edge-router-01",
            source="snmp_trap",
            description="CPU at 96% on edge-router-01 - packet processing overwhelmed",
            labels={**_topo_labels("edge-router-01"), "cpu_pct": "96"},
            delay_seconds_min=5, delay_seconds_max=20,
        ),
        CascadeAlert(
            alert_name="HighMemory",
            severity="warning",
            instance="edge-router-01",
            source="snmp_trap",
            description="Memory utilisation at 89% on edge-router-01",
            labels={**_topo_labels("edge-router-01"), "mem_pct": "89"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="HighBandwidth",
            severity="critical",
            instance="core-router-01",
            source="snmp_trap",
            description="Inbound bandwidth on Gi0/0/1 at 92% - DDoS traffic propagating",
            labels={**_topo_labels("core-router-01"), "interface": "Gi0/0/1", "bw_pct": "92"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="warning",
            instance="core-router-01",
            source="snmp_trap",
            description="CPU at 85% on core-router-01 - ACL processing load",
            labels={**_topo_labels("core-router-01"), "cpu_pct": "85"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="HighPacketLoss",
            severity="critical",
            instance="edge-router-01",
            source="prometheus",
            description="Packet loss at 35% on edge-router-01 - buffer overflow",
            labels={**_topo_labels("edge-router-01"), "loss_pct": "35"},
            delay_seconds_min=8, delay_seconds_max=25,
        ),
        CascadeAlert(
            alert_name="HighLatency",
            severity="warning",
            instance="edge-router-01",
            source="prometheus",
            description="RTT to upstream peers exceeded 500ms on edge-router-01",
            labels={**_topo_labels("edge-router-01"), "rtt_ms": "500"},
            delay_seconds_min=10, delay_seconds_max=35,
        ),
        CascadeAlert(
            alert_name="HighLatency",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="HTTP response time exceeded 5s on web-server-01 due to network congestion",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "latency_ms": "5000"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="HighLatency",
            severity="warning",
            instance="web-server-02",
            source="prometheus",
            description="HTTP response time exceeded 5s on web-server-02 due to network congestion",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "latency_ms": "5000"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="warning",
            instance="switch-01",
            source="snmp_trap",
            description="CPU at 75% on switch-01 - excessive broadcast traffic",
            labels={**_topo_labels("switch-01"), "cpu_pct": "75"},
            delay_seconds_min=10, delay_seconds_max=40,
        ),
        CascadeAlert(
            alert_name="ServiceDegraded",
            severity="warning",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy: backend response times exceeded SLA threshold (>3s)",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy", "threshold_ms": "3000"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Nginx 502/504 error rate at 40% on web-server-01",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "error_rate": "40"},
            delay_seconds_min=25, delay_seconds_max=70,
        ),
        CascadeAlert(
            alert_name="ConnectionPoolExhausted",
            severity="warning",
            instance="app-server-01",
            source="prometheus",
            description="Connection pool exhausted on app-server-01 - new connections timing out",
            labels={**_topo_labels("app-server-01"), "service": "api-gateway"},
            delay_seconds_min=30, delay_seconds_max=80,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="CPU at 88% on web-server-01 - handling connection backlog",
            labels={**_topo_labels("web-server-01"), "cpu_pct": "88"},
            delay_seconds_min=20, delay_seconds_max=55,
        ),
        # Firewall / IDS alerts
        CascadeAlert(
            alert_name="IntrusionDetected",
            severity="critical",
            instance="edge-router-01",
            source="syslog",
            description="IDS: SYN flood pattern detected from multiple source IPs",
            labels={**_topo_labels("edge-router-01"), "attack_type": "syn_flood", "service": "ids"},
            delay_seconds_min=3, delay_seconds_max=12,
        ),
        CascadeAlert(
            alert_name="TrafficAnomaly",
            severity="warning",
            instance="core-router-01",
            source="netflow",
            description="Unusual traffic pattern detected on core-router-01 - possible DDoS spillover",
            labels={**_topo_labels("core-router-01"), "service": "netflow"},
            delay_seconds_min=8, delay_seconds_max=25,
        ),
    ],
)


# ===========================================================================
#  Scenario 3: DNS Service Failure
#  Kịch bản 3: Lỗi dịch vụ DNS
# ===========================================================================

_scenario_dns_failure = FaultScenario(
    name="DNS Service Failure",
    description=(
        "CoreDNS crashes on the primary DNS server. All dependent services fail "
        "DNS resolution, causing cascading application-level failures."
    ),
    incident_id_prefix="INC-DNS",
    expected_total_min=25,
    expected_total_max=40,
    duration_minutes=15.0,
    tags=["dns", "application", "critical"],
    root_cause=CascadeAlert(
        alert_name="ProcessCrash",
        severity="critical",
        instance="dns-server-01",
        source="prometheus",
        description="CoreDNS process exited unexpectedly (OOM killed) on dns-server-01",
        labels={**_topo_labels("dns-server-01"), "service": "coredns", "exit_code": "137"},
        is_root_cause=True,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="dns-server-01",
            source="prometheus",
            description="DNS service (port 53) unresponsive on dns-server-01",
            labels={**_topo_labels("dns-server-01"), "service": "coredns", "port": "53"},
            delay_seconds_min=1, delay_seconds_max=3,
        ),
        CascadeAlert(
            alert_name="HighMemory",
            severity="warning",
            instance="dns-server-01",
            source="prometheus",
            description="Memory at 99% on dns-server-01 before CoreDNS crash",
            labels={**_topo_labels("dns-server-01"), "mem_pct": "99"},
            delay_seconds_min=0, delay_seconds_max=1,
        ),
        # DNS failover to secondary
        CascadeAlert(
            alert_name="DNSFailover",
            severity="warning",
            instance="dns-server-02",
            source="prometheus",
            description="dns-server-02 taking over as primary DNS - query rate spike to 15000 qps",
            labels={**_topo_labels("dns-server-02"), "service": "coredns", "qps": "15000"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="warning",
            instance="dns-server-02",
            source="prometheus",
            description="CPU at 91% on dns-server-02 - handling all DNS traffic",
            labels={**_topo_labels("dns-server-02"), "cpu_pct": "91"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="DNSResolutionSlow",
            severity="warning",
            instance="dns-server-02",
            source="prometheus",
            description="DNS resolution latency increased to 1800ms on dns-server-02 (overloaded)",
            labels={**_topo_labels("dns-server-02"), "latency_ms": "1800"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        # Application failures due to DNS
        CascadeAlert(
            alert_name="DNSResolutionFailed",
            severity="critical",
            instance="web-server-01",
            source="syslog",
            description="DNS resolution failed for api.internal.local on web-server-01",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "domain": "api.internal.local"},
            delay_seconds_min=5, delay_seconds_max=20,
        ),
        CascadeAlert(
            alert_name="DNSResolutionFailed",
            severity="critical",
            instance="web-server-02",
            source="syslog",
            description="DNS resolution failed for api.internal.local on web-server-02",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "domain": "api.internal.local"},
            delay_seconds_min=5, delay_seconds_max=25,
        ),
        CascadeAlert(
            alert_name="DNSResolutionFailed",
            severity="critical",
            instance="app-server-01",
            source="syslog",
            description="DNS resolution failed for db.internal.local on app-server-01",
            labels={**_topo_labels("app-server-01"), "service": "api-gateway", "domain": "db.internal.local"},
            delay_seconds_min=8, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="DNSResolutionFailed",
            severity="critical",
            instance="app-server-02",
            source="syslog",
            description="DNS resolution failed for db.internal.local on app-server-02",
            labels={**_topo_labels("app-server-02"), "service": "api-gateway", "domain": "db.internal.local"},
            delay_seconds_min=8, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="order-service failed to connect to database (DNS resolution failure)",
            labels={**_topo_labels("app-server-01"), "service": "order-service"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="payment-service failed to connect to database (DNS resolution failure)",
            labels={**_topo_labels("app-server-02"), "service": "payment-service"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Nginx 502 error rate at 65% on web-server-01 - upstream DNS failure",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "error_rate": "65"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-02",
            source="prometheus",
            description="Nginx 502 error rate at 60% on web-server-02 - upstream DNS failure",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "error_rate": "60"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="BackendDown",
            severity="critical",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy: backends for api-gateway unreachable (DNS failure)",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy", "backend": "api-gateway"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="ConnectionTimeout",
            severity="warning",
            instance="db-server-01",
            source="prometheus",
            description="PostgreSQL: replication connection to db-server-02 failed (DNS)",
            labels={**_topo_labels("db-server-01"), "service": "postgresql"},
            delay_seconds_min=20, delay_seconds_max=55,
        ),
        CascadeAlert(
            alert_name="DNSResolutionFailed",
            severity="warning",
            instance="log-server-01",
            source="syslog",
            description="Fluentd cannot resolve output endpoints - log shipping stalled",
            labels={**_topo_labels("log-server-01"), "service": "fluentd"},
            delay_seconds_min=10, delay_seconds_max=35,
        ),
        CascadeAlert(
            alert_name="DNSResolutionFailed",
            severity="warning",
            instance="monitor-server-01",
            source="syslog",
            description="Prometheus service discovery failing - cannot resolve targets",
            labels={**_topo_labels("monitor-server-01"), "service": "prometheus"},
            delay_seconds_min=10, delay_seconds_max=40,
        ),
        # DNS SERVFAIL responses
        CascadeAlert(
            alert_name="DNSServFail",
            severity="warning",
            instance="dns-server-02",
            source="prometheus",
            description="SERVFAIL rate at 25% on dns-server-02 - capacity overloaded",
            labels={**_topo_labels("dns-server-02"), "service": "coredns", "servfail_pct": "25"},
            delay_seconds_min=15, delay_seconds_max=40,
            repeat_count=3,
            repeat_interval_sec=45.0,
        ),
    ],
)


# ===========================================================================
#  Scenario 4: Switch Port Flapping
#  Kịch bản 4: Cổng switch nhấp nháy
# ===========================================================================

_scenario_port_flapping = FaultScenario(
    name="Switch Port Flapping",
    description=(
        "A distribution switch port flaps intermittently due to a bad cable or "
        "SFP module, causing routing instability and MAC address table churn."
    ),
    incident_id_prefix="INC-FLAP",
    expected_total_min=15,
    expected_total_max=25,
    duration_minutes=25.0,
    tags=["network", "switch", "flapping"],
    root_cause=CascadeAlert(
        alert_name="InterfaceFlap",
        severity="warning",
        instance="switch-01",
        source="snmp_trap",
        description="Port Gi1/0/12 on switch-01 flapping - link state toggling rapidly",
        labels={**_topo_labels("switch-01"), "interface": "Gi1/0/12", "flap_count": "15"},
        is_root_cause=True,
        repeat_count=8,
        repeat_interval_sec=60.0,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="MACAddressFlap",
            severity="warning",
            instance="switch-01",
            source="syslog",
            description="MAC address table flapping on switch-01 - multiple moves detected",
            labels={**_topo_labels("switch-01"), "mac_moves": "45"},
            delay_seconds_min=5, delay_seconds_max=20,
            repeat_count=4,
            repeat_interval_sec=90.0,
        ),
        CascadeAlert(
            alert_name="SpanningTreeChange",
            severity="warning",
            instance="switch-01",
            source="syslog",
            description="STP topology change detected on switch-01 VLAN 100",
            labels={**_topo_labels("switch-01"), "vlan": "100", "service": "stp"},
            delay_seconds_min=5, delay_seconds_max=15,
            repeat_count=3,
            repeat_interval_sec=120.0,
        ),
        CascadeAlert(
            alert_name="SpanningTreeChange",
            severity="info",
            instance="switch-03",
            source="syslog",
            description="STP topology change notification received on switch-03",
            labels={**_topo_labels("switch-03"), "vlan": "100", "service": "stp"},
            delay_seconds_min=8, delay_seconds_max=25,
            repeat_count=3,
            repeat_interval_sec=120.0,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="warning",
            instance="switch-01",
            source="snmp_trap",
            description="CPU at 72% on switch-01 - STP recomputation",
            labels={**_topo_labels("switch-01"), "cpu_pct": "72"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="PacketLoss",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Intermittent connectivity - 15% packet loss to web-server-01",
            labels={**_topo_labels("web-server-01"), "loss_pct": "15"},
            delay_seconds_min=15, delay_seconds_max=60,
            repeat_count=3,
            repeat_interval_sec=90.0,
        ),
        CascadeAlert(
            alert_name="HighLatency",
            severity="info",
            instance="app-server-01",
            source="prometheus",
            description="Intermittent latency spikes on app-server-01 (connected via switch-03)",
            labels={**_topo_labels("app-server-01"), "service": "api-gateway"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="InterfaceErrors",
            severity="warning",
            instance="switch-01",
            source="snmp_trap",
            description="CRC errors increasing on Gi1/0/12 - possible bad cable/SFP",
            labels={**_topo_labels("switch-01"), "interface": "Gi1/0/12", "crc_errors": "1250"},
            delay_seconds_min=2, delay_seconds_max=10,
        ),
        CascadeAlert(
            alert_name="OSPFNeighborFlap",
            severity="warning",
            instance="core-router-01",
            source="syslog",
            description="OSPF neighbor switch-01 flapping on core-router-01",
            labels={**_topo_labels("core-router-01"), "neighbor": "switch-01", "ospf_area": "0"},
            delay_seconds_min=15, delay_seconds_max=45,
            repeat_count=2,
            repeat_interval_sec=150.0,
        ),
    ],
)


# ===========================================================================
#  Scenario 5: Power Supply Failure
#  Kịch bản 5: Mất nguồn điện rack
# ===========================================================================

_scenario_power_failure = FaultScenario(
    name="Power Supply Failure",
    description=(
        "A PDU failure in rack-A2 causes multiple devices to lose power simultaneously. "
        "Servers, switches, and network equipment in the rack go offline."
    ),
    incident_id_prefix="INC-POWER",
    expected_total_min=20,
    expected_total_max=35,
    duration_minutes=10.0,
    tags=["infrastructure", "power", "critical"],
    root_cause=CascadeAlert(
        alert_name="PowerSupplyFailure",
        severity="critical",
        instance="switch-02",
        source="snmp_trap",
        description="PDU-A2 power supply failure in rack-A2 - all circuits offline",
        labels={**_topo_labels("switch-02"), "pdu": "PDU-A2", "service": "power"},
        is_root_cause=True,
    ),
    cascade_alerts=[
        # All rack-A2 devices go down almost simultaneously
        CascadeAlert(
            alert_name="HostDown",
            severity="critical",
            instance="switch-02",
            source="snmp_trap",
            description="switch-02 powered off - no response to SNMP polls",
            labels={**_topo_labels("switch-02"), "cause": "power_loss"},
            delay_seconds_min=0, delay_seconds_max=3,
        ),
        CascadeAlert(
            alert_name="HostDown",
            severity="critical",
            instance="db-server-01",
            source="prometheus",
            description="db-server-01 powered off - ICMP unreachable",
            labels={**_topo_labels("db-server-01"), "cause": "power_loss"},
            delay_seconds_min=0, delay_seconds_max=3,
        ),
        CascadeAlert(
            alert_name="HostDown",
            severity="critical",
            instance="db-server-02",
            source="prometheus",
            description="db-server-02 powered off - ICMP unreachable",
            labels={**_topo_labels("db-server-02"), "cause": "power_loss"},
            delay_seconds_min=0, delay_seconds_max=3,
        ),
        CascadeAlert(
            alert_name="HostDown",
            severity="critical",
            instance="dns-server-02",
            source="prometheus",
            description="dns-server-02 powered off in rack-A2",
            labels={**_topo_labels("dns-server-02"), "cause": "power_loss"},
            delay_seconds_min=0, delay_seconds_max=3,
        ),
        CascadeAlert(
            alert_name="HostDown",
            severity="critical",
            instance="core-router-02",
            source="snmp_trap",
            description="core-router-02 powered off in rack-A2",
            labels={**_topo_labels("core-router-02"), "cause": "power_loss"},
            delay_seconds_min=0, delay_seconds_max=3,
        ),
        # Upstream / downstream effects
        CascadeAlert(
            alert_name="BGPNeighborDown",
            severity="critical",
            instance="core-router-01",
            source="snmp_trap",
            description="BGP session with core-router-02 is DOWN (peer unreachable)",
            labels={**_topo_labels("core-router-01"), "bgp_peer": "core-router-02"},
            delay_seconds_min=3, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="BGPNeighborDown",
            severity="critical",
            instance="isp-border-02",
            source="snmp_trap",
            description="BGP session with core-router-02 DOWN - failover to ISP-A",
            labels={**_topo_labels("isp-border-02"), "bgp_peer": "core-router-02"},
            delay_seconds_min=3, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="UplinkDown",
            severity="critical",
            instance="switch-04",
            source="snmp_trap",
            description="switch-04 uplink to switch-02 is DOWN",
            labels={**_topo_labels("switch-04"), "interface": "uplink0"},
            delay_seconds_min=1, delay_seconds_max=5,
        ),
        # Database impact
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="db-server-01",
            source="prometheus",
            description="PostgreSQL on db-server-01 is DOWN (host offline)",
            labels={**_topo_labels("db-server-01"), "service": "postgresql", "port": "5432"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="db-server-01",
            source="prometheus",
            description="Redis on db-server-01 is DOWN (host offline)",
            labels={**_topo_labels("db-server-01"), "service": "redis", "port": "6379"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="ConnectionTimeout",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="app-server-01 cannot connect to PostgreSQL on db-server-01",
            labels={**_topo_labels("app-server-01"), "service": "order-service", "dependency": "postgresql"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="ConnectionTimeout",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="app-server-02 cannot connect to PostgreSQL on db-server-01",
            labels={**_topo_labels("app-server-02"), "service": "payment-service", "dependency": "postgresql"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="order-service on app-server-01 DOWN - database unavailable",
            labels={**_topo_labels("app-server-01"), "service": "order-service"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="payment-service on app-server-02 DOWN - database unavailable",
            labels={**_topo_labels("app-server-02"), "service": "payment-service"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        CascadeAlert(
            alert_name="BackendDown",
            severity="critical",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy: all backends for order-service marked DOWN",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy", "backend": "order-service"},
            delay_seconds_min=20, delay_seconds_max=50,
        ),
        # Monitoring observes multiple targets gone
        CascadeAlert(
            alert_name="TargetDown",
            severity="warning",
            instance="monitor-server-01",
            source="prometheus",
            description="Prometheus: 5 scrape targets in rack-A2 are DOWN",
            labels={**_topo_labels("monitor-server-01"), "service": "prometheus", "targets_down": "5"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Nginx 502/503 rate at 90% - all backend services unreachable",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "error_rate": "90"},
            delay_seconds_min=20, delay_seconds_max=55,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-02",
            source="prometheus",
            description="Nginx 502/503 rate at 88% - all backend services unreachable",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "error_rate": "88"},
            delay_seconds_min=20, delay_seconds_max=55,
        ),
    ],
)


# ===========================================================================
#  Scenario 6: Memory Leak on Application Server
#  Kịch bản 6: Rò rỉ bộ nhớ trên máy chủ ứng dụng
# ===========================================================================

_scenario_memory_leak = FaultScenario(
    name="Memory Leak on Application Server",
    description=(
        "Gradual memory leak in the order-service on app-server-01 leads to "
        "progressive degradation, eventually triggering OOM killer."
    ),
    incident_id_prefix="INC-MEMLEAK",
    expected_total_min=10,
    expected_total_max=20,
    duration_minutes=60.0,
    tags=["application", "memory", "gradual"],
    root_cause=CascadeAlert(
        alert_name="HighMemory",
        severity="warning",
        instance="app-server-01",
        source="prometheus",
        description="Memory usage steadily increasing on app-server-01: 75% and rising (order-service leak)",
        labels={**_topo_labels("app-server-01"), "service": "order-service", "mem_pct": "75"},
        is_root_cause=True,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="HighMemory",
            severity="warning",
            instance="app-server-01",
            source="prometheus",
            description="Memory usage at 85% on app-server-01 - swap utilisation increasing",
            labels={**_topo_labels("app-server-01"), "mem_pct": "85", "swap_pct": "30"},
            delay_seconds_min=600, delay_seconds_max=900,
        ),
        CascadeAlert(
            alert_name="HighMemory",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="Memory usage at 95% on app-server-01 - OOM imminent",
            labels={**_topo_labels("app-server-01"), "mem_pct": "95", "swap_pct": "80"},
            delay_seconds_min=1200, delay_seconds_max=1800,
        ),
        CascadeAlert(
            alert_name="HighSwap",
            severity="warning",
            instance="app-server-01",
            source="prometheus",
            description="Swap usage at 80% on app-server-01 - severe memory pressure",
            labels={**_topo_labels("app-server-01"), "swap_pct": "80"},
            delay_seconds_min=1200, delay_seconds_max=1800,
        ),
        CascadeAlert(
            alert_name="ServiceDegraded",
            severity="warning",
            instance="app-server-01",
            source="prometheus",
            description="order-service response time degraded to 3s (normal: 200ms)",
            labels={**_topo_labels("app-server-01"), "service": "order-service", "latency_ms": "3000"},
            delay_seconds_min=900, delay_seconds_max=1500,
        ),
        CascadeAlert(
            alert_name="GarbageCollectionPause",
            severity="warning",
            instance="app-server-01",
            source="prometheus",
            description="JVM GC pause times exceeding 5s on order-service (memory pressure)",
            labels={**_topo_labels("app-server-01"), "service": "order-service", "gc_pause_ms": "5000"},
            delay_seconds_min=900, delay_seconds_max=1500,
        ),
        # OOM kill
        CascadeAlert(
            alert_name="OOMKill",
            severity="critical",
            instance="app-server-01",
            source="syslog",
            description="Linux OOM killer terminated order-service (PID 12345) on app-server-01",
            labels={**_topo_labels("app-server-01"), "service": "order-service", "pid": "12345"},
            delay_seconds_min=2400, delay_seconds_max=3000,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="order-service on app-server-01 is DOWN after OOM kill",
            labels={**_topo_labels("app-server-01"), "service": "order-service"},
            delay_seconds_min=2400, delay_seconds_max=3010,
        ),
        # Downstream effects
        CascadeAlert(
            alert_name="BackendDown",
            severity="warning",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy: order-service backend on app-server-01 marked DOWN",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy", "backend": "order-service"},
            delay_seconds_min=2410, delay_seconds_max=3030,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Order API error rate increased to 50% on web-server-01",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "endpoint": "/api/orders"},
            delay_seconds_min=2420, delay_seconds_max=3060,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="info",
            instance="app-server-01",
            source="prometheus",
            description="CPU spike to 100% on app-server-01 during OOM kill / GC thrashing",
            labels={**_topo_labels("app-server-01"), "cpu_pct": "100"},
            delay_seconds_min=2350, delay_seconds_max=2900,
        ),
    ],
)


# ===========================================================================
#  Scenario 7: Certificate Expiry
#  Kịch bản 7: Hết hạn chứng chỉ TLS
# ===========================================================================

_scenario_cert_expiry = FaultScenario(
    name="Certificate Expiry",
    description=(
        "TLS certificate for *.internal.local expires. All HTTPS services using "
        "the wildcard cert start failing TLS handshakes."
    ),
    incident_id_prefix="INC-CERT",
    expected_total_min=15,
    expected_total_max=25,
    duration_minutes=10.0,
    tags=["security", "tls", "certificate"],
    root_cause=CascadeAlert(
        alert_name="CertificateExpired",
        severity="critical",
        instance="web-server-01",
        source="prometheus",
        description="TLS certificate for *.internal.local has EXPIRED on web-server-01",
        labels={
            **_topo_labels("web-server-01"),
            "service": "nginx",
            "domain": "*.internal.local",
            "expiry": "2026-11-08T00:00:00Z",
        },
        is_root_cause=True,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="CertificateExpired",
            severity="critical",
            instance="web-server-02",
            source="prometheus",
            description="TLS certificate for *.internal.local has EXPIRED on web-server-02",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "domain": "*.internal.local"},
            delay_seconds_min=0, delay_seconds_max=5,
        ),
        CascadeAlert(
            alert_name="CertificateExpired",
            severity="critical",
            instance="lb-server-01",
            source="prometheus",
            description="TLS certificate for *.internal.local has EXPIRED on lb-server-01 (HAProxy)",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy", "domain": "*.internal.local"},
            delay_seconds_min=0, delay_seconds_max=5,
        ),
        CascadeAlert(
            alert_name="TLSHandshakeFailure",
            severity="critical",
            instance="web-server-01",
            source="syslog",
            description="TLS handshake failures on web-server-01 - clients rejecting expired cert",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "error": "SSL_ERROR_EXPIRED"},
            delay_seconds_min=5, delay_seconds_max=30,
            repeat_count=5,
            repeat_interval_sec=20.0,
        ),
        CascadeAlert(
            alert_name="TLSHandshakeFailure",
            severity="critical",
            instance="web-server-02",
            source="syslog",
            description="TLS handshake failures on web-server-02 - clients rejecting expired cert",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "error": "SSL_ERROR_EXPIRED"},
            delay_seconds_min=5, delay_seconds_max=30,
            repeat_count=5,
            repeat_interval_sec=20.0,
        ),
        CascadeAlert(
            alert_name="TLSHandshakeFailure",
            severity="critical",
            instance="app-server-01",
            source="syslog",
            description="api-gateway cannot establish TLS to upstream services (expired cert)",
            labels={**_topo_labels("app-server-01"), "service": "api-gateway", "error": "CERTIFICATE_VERIFY_FAILED"},
            delay_seconds_min=10, delay_seconds_max=40,
        ),
        CascadeAlert(
            alert_name="TLSHandshakeFailure",
            severity="critical",
            instance="app-server-02",
            source="syslog",
            description="payment-service cannot establish TLS to upstream services (expired cert)",
            labels={**_topo_labels("app-server-02"), "service": "payment-service", "error": "CERTIFICATE_VERIFY_FAILED"},
            delay_seconds_min=10, delay_seconds_max=40,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="critical",
            instance="web-server-01",
            source="prometheus",
            description="100% of HTTPS requests failing on web-server-01 (cert expired)",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "error_rate": "100"},
            delay_seconds_min=10, delay_seconds_max=40,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="critical",
            instance="web-server-02",
            source="prometheus",
            description="100% of HTTPS requests failing on web-server-02 (cert expired)",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "error_rate": "100"},
            delay_seconds_min=10, delay_seconds_max=40,
        ),
        CascadeAlert(
            alert_name="BackendDown",
            severity="critical",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy: all HTTPS backends failing TLS handshake",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="order-service DOWN - cannot communicate securely with dependencies",
            labels={**_topo_labels("app-server-01"), "service": "order-service"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="payment-service DOWN - cannot communicate securely with dependencies",
            labels={**_topo_labels("app-server-02"), "service": "payment-service"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="CertificateExpiringSoon",
            severity="warning",
            instance="monitor-server-01",
            source="prometheus",
            description="Prometheus cert-exporter: *.internal.local cert expired 0 days ago",
            labels={**_topo_labels("monitor-server-01"), "service": "cert-exporter", "days_remaining": "0"},
            delay_seconds_min=0, delay_seconds_max=60,
        ),
    ],
)


# ===========================================================================
#  Scenario 8: BGP Route Hijack / Misconfiguration
#  Kịch bản 8: Chiếm / cấu hình sai tuyến BGP
# ===========================================================================

_scenario_bgp_hijack = FaultScenario(
    name="BGP Route Hijack / Misconfiguration",
    description=(
        "Wrong BGP routes advertised due to a misconfiguration on edge-router-02, "
        "causing traffic to be black-holed or misdirected."
    ),
    incident_id_prefix="INC-BGP",
    expected_total_min=20,
    expected_total_max=30,
    duration_minutes=20.0,
    tags=["network", "routing", "bgp"],
    root_cause=CascadeAlert(
        alert_name="BGPRouteLeak",
        severity="critical",
        instance="edge-router-02",
        source="syslog",
        description="BGP route leak detected: edge-router-02 advertising 10.0.0.0/8 with wrong AS path",
        labels={
            **_topo_labels("edge-router-02"),
            "prefix": "10.0.0.0/8",
            "as_path": "65000 65999",
            "service": "bgp",
        },
        is_root_cause=True,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="BGPPrefixAnomaly",
            severity="critical",
            instance="core-router-02",
            source="syslog",
            description="Unexpected BGP prefix 10.0.0.0/8 received from edge-router-02",
            labels={**_topo_labels("core-router-02"), "prefix": "10.0.0.0/8", "neighbor": "edge-router-02"},
            delay_seconds_min=2, delay_seconds_max=10,
        ),
        CascadeAlert(
            alert_name="BGPPrefixAnomaly",
            severity="critical",
            instance="core-router-01",
            source="syslog",
            description="BGP route for 10.0.0.0/8 changed - new AS path via edge-router-02",
            labels={**_topo_labels("core-router-01"), "prefix": "10.0.0.0/8"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="RoutingTableChange",
            severity="warning",
            instance="core-router-01",
            source="syslog",
            description="Routing table updated: 10.0.0.0/8 now points to edge-router-02 (suboptimal)",
            labels={**_topo_labels("core-router-01"), "route": "10.0.0.0/8", "next_hop": "edge-router-02"},
            delay_seconds_min=5, delay_seconds_max=20,
        ),
        CascadeAlert(
            alert_name="RoutingTableChange",
            severity="warning",
            instance="core-router-02",
            source="syslog",
            description="Routing table change: internal prefixes rerouted via edge-router-02",
            labels={**_topo_labels("core-router-02"), "event": "route_change"},
            delay_seconds_min=5, delay_seconds_max=20,
        ),
        # Traffic black-hole effects
        CascadeAlert(
            alert_name="HostUnreachable",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="app-server-01 unreachable from web-server-01 - traffic black-holed",
            labels={**_topo_labels("app-server-01"), "service": "api-gateway"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        CascadeAlert(
            alert_name="HostUnreachable",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="app-server-02 unreachable from web-server-02 - traffic misdirected",
            labels={**_topo_labels("app-server-02"), "service": "api-gateway"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="HostUnreachable",
            severity="critical",
            instance="db-server-01",
            source="prometheus",
            description="db-server-01 unreachable from app-server-01 - route to 10.x.x.x blackholed",
            labels={**_topo_labels("db-server-01"), "service": "postgresql"},
            delay_seconds_min=15, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="HighPacketLoss",
            severity="critical",
            instance="edge-router-02",
            source="prometheus",
            description="70% packet loss on edge-router-02 - routing loop suspected",
            labels={**_topo_labels("edge-router-02"), "loss_pct": "70"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="HighCPU",
            severity="warning",
            instance="edge-router-02",
            source="snmp_trap",
            description="CPU at 88% on edge-router-02 - processing misdirected traffic",
            labels={**_topo_labels("edge-router-02"), "cpu_pct": "88"},
            delay_seconds_min=10, delay_seconds_max=35,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-01",
            source="prometheus",
            description="order-service health check failed (network unreachable)",
            labels={**_topo_labels("app-server-01"), "service": "order-service"},
            delay_seconds_min=30, delay_seconds_max=80,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="payment-service health check failed (network unreachable)",
            labels={**_topo_labels("app-server-02"), "service": "payment-service"},
            delay_seconds_min=30, delay_seconds_max=80,
        ),
        CascadeAlert(
            alert_name="BackendDown",
            severity="critical",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy: all backends unreachable - suspected routing issue",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy"},
            delay_seconds_min=35, delay_seconds_max=90,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Nginx 502 rate at 75% - backend connectivity lost",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "error_rate": "75"},
            delay_seconds_min=35, delay_seconds_max=90,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-02",
            source="prometheus",
            description="Nginx 502 rate at 70% - backend connectivity lost",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "error_rate": "70"},
            delay_seconds_min=35, delay_seconds_max=90,
        ),
        CascadeAlert(
            alert_name="TracerouteAnomaly",
            severity="warning",
            instance="monitor-server-01",
            source="prometheus",
            description="Traceroute to 10.0.0.0/8 shows unexpected path via AS65999",
            labels={**_topo_labels("monitor-server-01"), "service": "blackbox-exporter"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="BGPPrefixCount",
            severity="warning",
            instance="edge-router-02",
            source="snmp_trap",
            description="BGP prefix count on edge-router-02 anomalously high: 15000 (normal: 800)",
            labels={**_topo_labels("edge-router-02"), "prefix_count": "15000", "normal": "800"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
    ],
)


# ===========================================================================
#  Scenario 9: Storage Full on Log Server
#  Kịch bản 9: Đầy ổ đĩa máy chủ log
# ===========================================================================

_scenario_storage_full = FaultScenario(
    name="Storage Full on Log Server",
    description=(
        "Disk space on log-server-01 is completely exhausted. Elasticsearch "
        "stops indexing, Fluentd buffers fill up, and log pipeline fails."
    ),
    incident_id_prefix="INC-DISK",
    expected_total_min=10,
    expected_total_max=15,
    duration_minutes=30.0,
    tags=["infrastructure", "storage", "logging"],
    root_cause=CascadeAlert(
        alert_name="DiskFull",
        severity="critical",
        instance="log-server-01",
        source="prometheus",
        description="Disk usage at 99% on /var/lib/elasticsearch on log-server-01",
        labels={**_topo_labels("log-server-01"), "mount": "/var/lib/elasticsearch", "usage_pct": "99"},
        is_root_cause=True,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="ServiceDegraded",
            severity="critical",
            instance="log-server-01",
            source="prometheus",
            description="Elasticsearch refusing new writes - disk watermark exceeded",
            labels={**_topo_labels("log-server-01"), "service": "elasticsearch", "watermark": "flood_stage"},
            delay_seconds_min=5, delay_seconds_max=15,
        ),
        CascadeAlert(
            alert_name="ServiceDegraded",
            severity="warning",
            instance="log-server-01",
            source="prometheus",
            description="Elasticsearch indices set to read-only - flood stage watermark hit",
            labels={**_topo_labels("log-server-01"), "service": "elasticsearch", "status": "read_only"},
            delay_seconds_min=5, delay_seconds_max=20,
        ),
        CascadeAlert(
            alert_name="BufferOverflow",
            severity="warning",
            instance="log-server-01",
            source="prometheus",
            description="Fluentd output buffer full - cannot ship logs to Elasticsearch",
            labels={**_topo_labels("log-server-01"), "service": "fluentd", "buffer_pct": "100"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        CascadeAlert(
            alert_name="HighMemory",
            severity="warning",
            instance="log-server-01",
            source="prometheus",
            description="Memory at 88% on log-server-01 - Fluentd buffering in memory",
            labels={**_topo_labels("log-server-01"), "mem_pct": "88"},
            delay_seconds_min=30, delay_seconds_max=90,
        ),
        CascadeAlert(
            alert_name="LogIngestionFailed",
            severity="warning",
            instance="web-server-01",
            source="syslog",
            description="Fluentd forwarder on web-server-01 - upstream log-server-01 rejecting data",
            labels={**_topo_labels("web-server-01"), "service": "fluentd"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="LogIngestionFailed",
            severity="warning",
            instance="app-server-01",
            source="syslog",
            description="Fluentd forwarder on app-server-01 - upstream log-server-01 rejecting data",
            labels={**_topo_labels("app-server-01"), "service": "fluentd"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="warning",
            instance="log-server-01",
            source="prometheus",
            description="Kibana returning errors - Elasticsearch indices read-only",
            labels={**_topo_labels("log-server-01"), "service": "kibana"},
            delay_seconds_min=10, delay_seconds_max=30,
        ),
        CascadeAlert(
            alert_name="DiskIOHigh",
            severity="warning",
            instance="log-server-01",
            source="prometheus",
            description="Disk I/O wait at 65% on log-server-01 - filesystem struggling",
            labels={**_topo_labels("log-server-01"), "iowait_pct": "65"},
            delay_seconds_min=10, delay_seconds_max=40,
        ),
        CascadeAlert(
            alert_name="InodeExhaustion",
            severity="warning",
            instance="log-server-01",
            source="prometheus",
            description="Inode usage at 92% on /var/lib/elasticsearch - too many small files",
            labels={**_topo_labels("log-server-01"), "mount": "/var/lib/elasticsearch", "inode_pct": "92"},
            delay_seconds_min=0, delay_seconds_max=10,
        ),
    ],
)


# ===========================================================================
#  Scenario 10: Dual Concurrent Incidents
#  Kịch bản 10: Hai sự cố đồng thời
# ===========================================================================

# This scenario combines aspects of two independent faults occurring at
# similar times to test that the clustering algorithm can correctly
# separate them into two distinct incident clusters.
# Kịch bản kết hợp hai sự cố độc lập xảy ra cùng lúc để kiểm thử khả năng
# phân tách cụm của thuật toán.

_dual_incident_A = FaultScenario(
    name="Dual Incident - NTP Drift",
    description=(
        "NTP server failure causes time drift on multiple hosts, leading to "
        "certificate validation failures and log timestamp mismatches."
    ),
    incident_id_prefix="INC-DUAL-A",
    expected_total_min=15,
    expected_total_max=25,
    duration_minutes=20.0,
    tags=["infrastructure", "ntp", "time"],
    root_cause=CascadeAlert(
        alert_name="ServiceDown",
        severity="critical",
        instance="ntp-server-01",
        source="prometheus",
        description="Chrony NTP service DOWN on ntp-server-01 - no time source available",
        labels={**_topo_labels("ntp-server-01"), "service": "chrony", "port": "123"},
        is_root_cause=True,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="ClockDrift",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Clock drift >500ms detected on web-server-01 (NTP unreachable)",
            labels={**_topo_labels("web-server-01"), "drift_ms": "500"},
            delay_seconds_min=120, delay_seconds_max=300,
        ),
        CascadeAlert(
            alert_name="ClockDrift",
            severity="warning",
            instance="web-server-02",
            source="prometheus",
            description="Clock drift >600ms detected on web-server-02 (NTP unreachable)",
            labels={**_topo_labels("web-server-02"), "drift_ms": "600"},
            delay_seconds_min=120, delay_seconds_max=300,
        ),
        CascadeAlert(
            alert_name="ClockDrift",
            severity="warning",
            instance="app-server-01",
            source="prometheus",
            description="Clock drift >800ms detected on app-server-01",
            labels={**_topo_labels("app-server-01"), "drift_ms": "800"},
            delay_seconds_min=180, delay_seconds_max=400,
        ),
        CascadeAlert(
            alert_name="ClockDrift",
            severity="warning",
            instance="db-server-01",
            source="prometheus",
            description="Clock drift >1200ms detected on db-server-01",
            labels={**_topo_labels("db-server-01"), "drift_ms": "1200"},
            delay_seconds_min=240, delay_seconds_max=500,
        ),
        CascadeAlert(
            alert_name="TLSHandshakeFailure",
            severity="warning",
            instance="app-server-01",
            source="syslog",
            description="TLS handshake failures due to clock skew on app-server-01",
            labels={**_topo_labels("app-server-01"), "error": "CLOCK_SKEW", "service": "api-gateway"},
            delay_seconds_min=300, delay_seconds_max=600,
        ),
        CascadeAlert(
            alert_name="ReplicationLag",
            severity="warning",
            instance="db-server-02",
            source="prometheus",
            description="PostgreSQL replication lag increasing - timestamp mismatch (clock drift)",
            labels={**_topo_labels("db-server-02"), "service": "postgresql-replica", "lag_ms": "3000"},
            delay_seconds_min=300, delay_seconds_max=600,
        ),
        CascadeAlert(
            alert_name="LogTimestampMismatch",
            severity="info",
            instance="log-server-01",
            source="prometheus",
            description="Log timestamp anomalies detected - events arriving with future timestamps",
            labels={**_topo_labels("log-server-01"), "service": "elasticsearch"},
            delay_seconds_min=180, delay_seconds_max=450,
        ),
        CascadeAlert(
            alert_name="NTPUnreachable",
            severity="warning",
            instance="monitor-server-01",
            source="prometheus",
            description="NTP server ntp-server-01 unreachable from monitor-server-01",
            labels={**_topo_labels("monitor-server-01"), "service": "chrony", "ntp_server": "ntp-server-01"},
            delay_seconds_min=60, delay_seconds_max=180,
        ),
        CascadeAlert(
            alert_name="NTPUnreachable",
            severity="warning",
            instance="core-router-01",
            source="syslog",
            description="NTP synchronisation lost on core-router-01",
            labels={**_topo_labels("core-router-01"), "service": "ntp"},
            delay_seconds_min=60, delay_seconds_max=180,
        ),
    ],
)


_dual_incident_B = FaultScenario(
    name="Dual Incident - Firewall Rule Misconfiguration",
    description=(
        "Firewall rule change on switch-04 accidentally blocks traffic to the "
        "dc-west servers, independently from the NTP issue in dc-east."
    ),
    incident_id_prefix="INC-DUAL-B",
    expected_total_min=12,
    expected_total_max=20,
    duration_minutes=15.0,
    tags=["security", "firewall", "misconfiguration"],
    root_cause=CascadeAlert(
        alert_name="ACLChange",
        severity="warning",
        instance="switch-04",
        source="syslog",
        description="ACL rule change on switch-04 - new deny rule blocking TCP/443 to 10.20.0.0/16",
        labels={**_topo_labels("switch-04"), "acl": "INBOUND-FILTER", "action": "deny", "port": "443"},
        is_root_cause=True,
    ),
    cascade_alerts=[
        CascadeAlert(
            alert_name="HostUnreachable",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="app-server-02 HTTPS port unreachable from lb-server-01",
            labels={**_topo_labels("app-server-02"), "service": "api-gateway", "port": "443"},
            delay_seconds_min=5, delay_seconds_max=20,
        ),
        CascadeAlert(
            alert_name="HostUnreachable",
            severity="critical",
            instance="log-server-01",
            source="prometheus",
            description="log-server-01 port 9200 unreachable - Elasticsearch inaccessible",
            labels={**_topo_labels("log-server-01"), "service": "elasticsearch", "port": "9200"},
            delay_seconds_min=5, delay_seconds_max=20,
        ),
        CascadeAlert(
            alert_name="ServiceDown",
            severity="critical",
            instance="app-server-02",
            source="prometheus",
            description="payment-service health check failed on app-server-02 (port blocked)",
            labels={**_topo_labels("app-server-02"), "service": "payment-service"},
            delay_seconds_min=15, delay_seconds_max=45,
        ),
        CascadeAlert(
            alert_name="BackendDown",
            severity="warning",
            instance="lb-server-01",
            source="prometheus",
            description="HAProxy: payment-service backend on app-server-02 marked DOWN",
            labels={**_topo_labels("lb-server-01"), "service": "haproxy", "backend": "payment-service"},
            delay_seconds_min=20, delay_seconds_max=50,
        ),
        CascadeAlert(
            alert_name="ConnectionTimeout",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Connection timeout to payment API endpoint via lb-server-01",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "endpoint": "/api/payments"},
            delay_seconds_min=20, delay_seconds_max=60,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-01",
            source="prometheus",
            description="Payment API error rate at 100% on web-server-01",
            labels={**_topo_labels("web-server-01"), "service": "nginx", "endpoint": "/api/payments"},
            delay_seconds_min=25, delay_seconds_max=65,
        ),
        CascadeAlert(
            alert_name="HighErrorRate",
            severity="warning",
            instance="web-server-02",
            source="prometheus",
            description="Payment API error rate at 100% on web-server-02",
            labels={**_topo_labels("web-server-02"), "service": "nginx", "endpoint": "/api/payments"},
            delay_seconds_min=25, delay_seconds_max=65,
        ),
        CascadeAlert(
            alert_name="FirewallDrop",
            severity="info",
            instance="switch-04",
            source="syslog",
            description="ACL INBOUND-FILTER dropping packets: src=10.10.x.x dst=10.20.x.x proto=TCP dport=443",
            labels={**_topo_labels("switch-04"), "acl": "INBOUND-FILTER", "packets_dropped": "25000"},
            delay_seconds_min=5, delay_seconds_max=15,
            repeat_count=4,
            repeat_interval_sec=60.0,
        ),
        CascadeAlert(
            alert_name="LogIngestionFailed",
            severity="warning",
            instance="web-server-02",
            source="syslog",
            description="Cannot ship logs to log-server-01 - connection refused",
            labels={**_topo_labels("web-server-02"), "service": "fluentd"},
            delay_seconds_min=15, delay_seconds_max=40,
        ),
    ],
)


# ===========================================================================
#  Master Scenario List - Danh sách tổng hợp tất cả kịch bản
# ===========================================================================

FAULT_SCENARIOS: List[FaultScenario] = [
    _scenario_core_router_link_down,    # 1. Core Router Link Down
    _scenario_ddos_flood,               # 2. DDoS / Traffic Flood
    _scenario_dns_failure,              # 3. DNS Service Failure
    _scenario_port_flapping,            # 4. Switch Port Flapping
    _scenario_power_failure,            # 5. Power Supply Failure
    _scenario_memory_leak,              # 6. Memory Leak
    _scenario_cert_expiry,              # 7. Certificate Expiry
    _scenario_bgp_hijack,              # 8. BGP Route Hijack
    _scenario_storage_full,             # 9. Storage Full
    _dual_incident_A,                   # 10a. Dual Concurrent - NTP Drift
    _dual_incident_B,                   # 10b. Dual Concurrent - Firewall Misconfig
]


# ===========================================================================
#  Utility Functions - Hàm tiện ích
# ===========================================================================

def get_scenario_by_name(name: str) -> Optional[FaultScenario]:
    """Tìm kịch bản theo tên (không phân biệt hoa/thường).
    Retrieve a scenario by name (case-insensitive).
    """
    name_lower = name.lower()
    for scenario in FAULT_SCENARIOS:
        if scenario.name.lower() == name_lower:
            return scenario
    return None


def get_all_scenario_names() -> List[str]:
    """Trả về danh sách tên tất cả kịch bản.
    Return a list of all scenario names.
    """
    return [s.name for s in FAULT_SCENARIOS]
