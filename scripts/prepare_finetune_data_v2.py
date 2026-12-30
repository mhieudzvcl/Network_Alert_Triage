# -*- coding: utf-8 -*-
"""
Prepare In-Domain + Multi-Topology Fine-Tuning Dataset v2 (0% LLM-Generated Data)
=================================================================================

Giải quyết triệt để vấn đề Domain Gap giữa bộ mô phỏng cũ và hạ tầng Docker Lab thật:
- **0% LLM tạo dữ liệu**: Toàn bộ input đến từ cụm cảnh báo thật của Prometheus/Alertmanager
  (Docker Lab) + Entity Randomization + bộ lan truyền xác định theo luật topo 21 thiết bị.
  Toàn bộ đáp án JSON (target) sinh xác định từ Ground Truth + Runbook kỹ thuật chuẩn + SLA.
- **Tách tập chống rò rỉ nghiêm ngặt (Leak-Free Split)**:
    1. `results/finetune_train_v2.jsonl` (~900+ mẫu Train):
       - Part A: 36 cụm thật từ Docker Lab `round_01`..`round_04` (augment nhẹ timestamp/thứ tự/nhiễu)
       - Part B: 10 hạ tầng Prometheus đa dạng (Entity Randomization: đổi tên host/IP/port/endpoint
         + thêm kịch bản suy giảm P2/P3/P4) để chống học vẹt 6 tên container.
       - Part C: 11 kịch bản mạng doanh nghiệp (BGP, DDoS, Core Router, Port Flapping, OOM, TLS, Disk...)
         đã thống nhất cùng format prompt kèm Topology & SLA.
    2. `results/finetune_val_v2.jsonl` (120 mẫu Validation ngoài miền — Unseen Topologies):
       - 60 mẫu từ 3 hạ tầng Prometheus MỚI HOÀN TOÀN (tên máy & IP chưa từng xuất hiện trong Train)
       - 60 mẫu từ 11 kịch bản mạng doanh nghiệp (seed độc lập chưa từng xuất hiện trong Train)
    3. `results/finetune_test_real_docker.jsonl` (18 cụm THẬT 100% nguyên bản từ `round_05` + `round_06`):
       - Hold-out hoàn toàn khỏi tập Train — dùng so sánh trực tiếp 3 mô hình:
         Base Qwen2.5-3B vs Fine-Tuned QLoRA Qwen2.5-3B vs Cloud Groq openai/gpt-oss-120b.

Cách chạy:
    python scripts/prepare_finetune_data_v2.py
"""

from __future__ import annotations

import copy
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.run_experiment import load_real_alerts_with_gt  # noqa: E402
from src.data_generator.alert_generator import AlertGenerator  # noqa: E402
from src.data_generator.fault_scenarios import NETWORK_TOPOLOGY, get_all_scenario_names  # noqa: E402

# System prompt gọn, chuẩn kỹ thuật NOC (tiết kiệm ~55% token train, giữ trọn Guardrails + Tiếng Việt)
COMPACT_SYSTEM_PROMPT = """Bạn là Chuyên gia Phân tích Vận hành Mạng (Senior NOC Analyst).
Nhiệm vụ: Phân tích cụm cảnh báo mạng đã gom nhóm (kèm ngữ cảnh Topology & chính sách SLA), xác định nguyên nhân gốc (Root Cause), xếp mức ưu tiên ITIL (P1/P2/P3/P4), liệt kê dịch vụ bị ảnh hưởng, viết tóm tắt ngắn gọn và bước khắc phục khả thi bằng tiếng Việt.

Quy tắc bắt buộc (Guardrails):
1. CHỈ trả về duy nhất một đối tượng JSON hợp lệ gồm các khóa: root_cause, priority, affected_services, incident_summary, remediation_steps.
2. KHÔNG bịa đặt địa chỉ IP, tên thiết bị (hostname) hoặc dịch vụ không xuất hiện trong danh sách cảnh báo hoặc ngữ cảnh Topology đầu vào.
3. Giữ nguyên định danh kỹ thuật (hostname, IP, cổng, tên luật cảnh báo, lệnh CLI) và phân loại ưu tiên đúng theo chính sách SLA cung cấp."""

# Ngữ cảnh Topology + SLA chuẩn của cụm Docker Lab thật (không chứa đáp án sự cố)
DOCKER_LAB_TOPOLOGY = (
    "web-nginx (172.28.1.10:80, proxy) -> app-api (172.28.1.11:8000, backend); "
    "app-api (/db-check, /health) -> postgres-db (172.28.1.12:5432); "
    "app-api (/health) -> redis-cache (172.28.1.13:6379); "
    "app-api (/dns-check, /health) -> coredns (172.28.1.15:53); "
    "net-gateway (172.28.1.14, gateway). "
    "SLA: Mất dịch vụ hoàn toàn / có cảnh báo CRITICAL (ServiceDown, 5xx, PortUnreachable, HostUnreachable, DNSFailed) -> P1; "
    "chỉ suy giảm độ trễ mức WARNING (HighLatency) chưa sập dịch vụ -> P2; "
    "cảnh báo tài nguyên/lưu trữ chưa gián đoạn khách hàng -> P3; cảnh báo thông tin -> P4."
)

DOCKER_IP_OF = {
    "web-nginx": "172.28.1.10",
    "app-api": "172.28.1.11",
    "postgres-db": "172.28.1.12",
    "redis-cache": "172.28.1.13",
    "net-gateway": "172.28.1.14",
    "coredns": "172.28.1.15",
}

# Runbook chuẩn xác định 100% theo loại sự cố (0% LLM sinh)
DOCKER_RUNBOOKS: Dict[str, Dict[str, Any]] = {
    "db_outage": {
        "title": "Mất kết nối hoặc dừng dịch vụ cơ sở dữ liệu PostgreSQL",
        "remediation": [
            "Kiểm tra trạng thái container/dịch vụ {db} ({db_ip}:5432) bằng lệnh docker ps / systemctl status postgresql.",
            "Kiểm tra kết nối TCP tới {db}:{db_port} và log PostgreSQL để xác định nguyên nhân dừng đột ngột.",
            "Khởi động lại dịch vụ {db} và xác minh endpoint /db-check trên {api} và {web} phục hồi HTTP 200.",
        ],
    },
    "dns_outage": {
        "title": "Dịch vụ phân giải tên miền nội bộ DNS ngừng hoạt động",
        "remediation": [
            "Kiểm tra trạng thái tiến trình DNS trên {dns} ({dns_ip}:53) và kiểm tra cổng UDP/TCP 53.",
            "Thử truy vấn phân giải tên miền nội bộ bằng dig @{dns_ip} api.internal.local.",
            "Khởi động lại dịch vụ DNS trên {dns} và xác nhận endpoint /dns-check trên {api}, {web} hết lỗi 5xx/latency.",
        ],
    },
    "cache_outage": {
        "title": "Mất kết nối hoặc dừng dịch vụ bộ nhớ đệm Redis",
        "remediation": [
            "Kiểm tra trạng thái container/dịch vụ {cache} ({cache_ip}:6379) và kết nối TCP cổng 6379.",
            "Chạy kiểm tra phản hồi redis-cli -h {cache_ip} PING và rà soát log bộ nhớ/OOM.",
            "Khởi động lại {cache} và xác minh healthcheck /health trên {api}, {web} trở lại bình thường.",
        ],
    },
    "network_partition": {
        "title": "Cô lập mạng hoặc mất kết nối tới tầng Backend API",
        "remediation": [
            "Kiểm tra kết nối mạng nội bộ và trạng thái interface/bridge của {api} ({api_ip}:8000).",
            "Kiểm tra ping ICMP và cổng TCP 8000 từ {web} tới {api}, đối chiếu cấu hình docker network/firewall.",
            "Kết nối lại mạng hoặc khởi động lại {api}, sau đó kiểm tra HTTP 200 qua proxy {web}.",
        ],
    },
    "web_outage": {
        "title": "Dịch vụ Reverse Proxy Web ngừng hoạt động hoặc từ chối kết nối",
        "remediation": [
            "Kiểm tra trạng thái dịch vụ proxy trên {web} ({web_ip}:80) và kiểm tra cấu hình nginx -t.",
            "Kiểm tra cổng TCP 80 và log lỗi tại /var/log/nginx/error.log trên {web}.",
            "Khởi động lại {web} và xác minh probe HTTP tới /api/health trả về trạng thái thành công.",
        ],
    },
    "network_latency": {
        "title": "Nghẽn mạng hoặc suy hao đường truyền gây tăng độ trễ tại Gateway",
        "remediation": [
            "Kiểm tra cấu hình hàng đợi gói tin (tc qdisc show) và tỷ lệ mất gói trên {gw} ({gw_ip}).",
            "Đo kiểm ping/mtr từ {gw} tới các node nội bộ để khoanh vùng điểm nghẽn băng thông.",
            "Gỡ bỏ giới hạn suy hao/tắc nghẽn trên {gw} và theo dõi độ trễ ICMP trở về dưới 80ms.",
        ],
    },
}

# 10 hạ tầng doanh nghiệp Prometheus khác nhau cho Train (Entity Randomization)
TRAIN_PROM_ENVIRONMENTS = [
    {"web": "edge-proxy-01", "api": "order-api", "db": "pg-primary", "cache": "redis-sess", "dns": "bind-dns-01", "gw": "gw-core-01", "subnet": "10.10.1"},
    {"web": "nginx-fe-01", "api": "billing-svc", "db": "db-billing", "cache": "cache-bill", "dns": "coredns-a", "gw": "rtr-edge-a", "subnet": "10.20.4"},
    {"web": "ingress-gw", "api": "auth-api", "db": "postgres-auth", "cache": "redis-token", "dns": "dns-internal", "gw": "nat-gw-01", "subnet": "10.30.8"},
    {"web": "lb-web-02", "api": "inventory-api", "db": "pg-inv-01", "cache": "redis-inv", "dns": "dns-corp-01", "gw": "gw-dc1", "subnet": "10.40.2"},
    {"web": "proxy-hcm", "api": "portal-backend", "db": "db-portal", "cache": "redis-portal", "dns": "dns-hcm", "gw": "gw-hcm-01", "subnet": "192.168.50"},
    {"web": "web-gw-prod", "api": "checkout-api", "db": "pg-checkout", "cache": "redis-cart", "dns": "coredns-prod", "gw": "edge-gw-prod", "subnet": "10.50.10"},
    {"web": "haproxy-01", "api": "catalog-api", "db": "pg-catalog", "cache": "redis-cat", "dns": "dns-resolver-1", "gw": "gw-zone-a", "subnet": "10.60.3"},
    {"web": "nginx-dmz", "api": "crm-api", "db": "postgres-crm", "cache": "redis-crm", "dns": "dns-dmz", "gw": "fw-gw-dmz", "subnet": "172.16.20"},
    {"web": "fe-proxy-03", "api": "user-service", "db": "pg-users", "cache": "redis-users", "dns": "coredns-03", "gw": "gw-rack-03", "subnet": "172.20.5"},
    {"web": "web-tier-01", "api": "analytics-api", "db": "pg-analytics", "cache": "redis-rt", "dns": "dns-cluster", "gw": "net-gw-02", "subnet": "10.70.1"},
]

# 3 hạ tầng Prometheus MỚI HOÀN TOÀN chỉ dùng cho Validation (Unseen Topologies)
VAL_PROM_ENVIRONMENTS = [
    {"web": "ng-edge-z1", "api": "pay-api", "db": "pg-ledger", "cache": "redis-pay", "dns": "dns-z1", "gw": "gw-z1", "subnet": "10.91.1"},
    {"web": "proxy-sg-01", "api": "core-api-sg", "db": "db-main-sg", "cache": "cache-sg", "dns": "coredns-sg", "gw": "gw-sg-01", "subnet": "10.92.2"},
    {"web": "lb-cloud-01", "api": "shop-api", "db": "pg-shop-db", "cache": "redis-shop", "dns": "dns-cloud", "gw": "gw-cloud", "subnet": "10.93.3"},
]

# Gold labels cho 11 kịch bản Enterprise Network (từ prepare_finetune_data.py)
ENTERPRISE_GOLD_LABELS: Dict[str, Dict[str, Any]] = {
    "Core Router Link Down": {
        "priority": "P1",
        "remediation": [
            "Kiểm tra trạng thái vật lý cổng uplink trên core-router-01 (show interfaces).",
            "Xác minh định tuyến BGP/OSPF đã chuyển sang tuyến dự phòng core-router-02.",
            "Kiểm tra cáp quang/module SFP tại rack lõi và khôi phục kết nối uplink.",
        ],
    },
    "DDoS Traffic Flood": {
        "priority": "P1",
        "remediation": [
            "Kích hoạt chính sách giới hạn tốc độ (rate-limiting) và lọc lưu lượng bất thường tại edge-router.",
            "Bật blackhole routing hoặc chuyển hướng qua scrub center cho dải IP đích bị tấn công.",
            "Theo dõi mức sử dụng CPU và băng thông trên web-server-01 và lb-server-01.",
        ],
    },
    "DNS Service Failure": {
        "priority": "P1",
        "remediation": [
            "Kiểm tra trạng thái dịch vụ DNS trên dns-server-01 (systemctl status coredns/named).",
            "Xác minh truy vấn DNS dự phòng đã chuyển sang dns-server-02.",
            "Khởi động lại tiến trình DNS và kiểm tra log lỗi cấu hình zone.",
        ],
    },
    "Switch Port Flapping": {
        "priority": "P2",
        "remediation": [
            "Kiểm tra log giao diện cổng trunk trên switch và trạng thái STP.",
            "Tạm thời cô lập (shutdown) cổng bị chập chờn để ổn định bảng MAC/OSPF.",
            "Kiểm tra đầu nối cáp và suy hao quang trên cổng bị lỗi.",
        ],
    },
    "Power Supply Failure": {
        "priority": "P1",
        "remediation": [
            "Kiểm tra nguồn PDU và UPS tại tủ rack bị mất điện.",
            "Xác minh các dịch vụ dự phòng ở rack khác đã tiếp nhận tải.",
            "Khởi động lại các máy chủ theo thứ tự ưu tiên sau khi khôi phục nguồn.",
        ],
    },
    "Memory Leak on Application Server": {
        "priority": "P2",
        "remediation": [
            "Thu thập heap dump của tiến trình ứng dụng trên app-server-01 trước khi restart.",
            "Khởi động lại dịch vụ ứng dụng để giải phóng bộ nhớ và khôi phục phục vụ.",
            "Giám sát biểu đồ RAM và siết giới hạn memory cgroup/JVM heap.",
        ],
    },
    "Certificate Expiry": {
        "priority": "P2",
        "remediation": [
            "Kiểm tra thời hạn chứng chỉ TLS trên lb-server-01 và web-server-01.",
            "Gia hạn và triển khai chứng chỉ mới qua certbot/ACME.",
            "Tải lại cấu hình proxy và xác minh bắt tay HTTPS thành công.",
        ],
    },
    "BGP Route Hijack / Misconfiguration": {
        "priority": "P1",
        "remediation": [
            "Kiểm tra bảng định tuyến BGP và đối chiếu prefix filter trên edge-router-01.",
            "Áp dụng RPKI/prefix-list chặt chẽ để chặn route quảng bá sai.",
            "Liên hệ nhà cung cấp upstream nếu phát hiện route hijack từ AS ngoài.",
        ],
    },
    "Storage Full on Log Server": {
        "priority": "P3",
        "remediation": [
            "Kiểm tra dung lượng phân vùng /var/log và các chỉ mục log trên log-server-01.",
            "Xóa hoặc nén các tệp log cũ quá hạn lưu trữ (logrotate).",
            "Khởi động lại pipeline thu thập log và theo dõi mức đĩa trống.",
        ],
    },
    "Dual Incident - NTP Drift": {
        "priority": "P3",
        "remediation": [
            "Kiểm tra trạng thái đồng bộ chrony/NTP trên ntp-server-01.",
            "Cập nhật lại nguồn NTP upstream tin cậy và ép đồng bộ thời gian.",
        ],
    },
    "Dual Incident - Firewall Rule Misconfiguration": {
        "priority": "P2",
        "remediation": [
            "Kiểm tra các thay đổi rule firewall gần nhất và khôi phục cấu hình trước đó (rollback).",
            "Xác minh kết nối từ tầng ứng dụng đến cơ sở dữ liệu đã thông suốt.",
        ],
    },
}


def _env_ips(env: Dict[str, str]) -> Dict[str, str]:
    sub = env["subnet"]
    return {
        env["web"]: f"{sub}.10",
        env["api"]: f"{sub}.11",
        env["db"]: f"{sub}.12",
        env["cache"]: f"{sub}.13",
        env["gw"]: f"{sub}.14",
        env["dns"]: f"{sub}.15",
    }


def _env_topology_hint(env: Dict[str, str]) -> str:
    ips = _env_ips(env)
    return (
        f"{env['web']} ({ips[env['web']]}:80, proxy) -> {env['api']} ({ips[env['api']]}:8000, backend); "
        f"{env['api']} (/db-check, /health) -> {env['db']} ({ips[env['db']]}:5432); "
        f"{env['api']} (/health) -> {env['cache']} ({ips[env['cache']]}:6379); "
        f"{env['api']} (/dns-check, /health) -> {env['dns']} ({ips[env['dns']]}:53); "
        f"{env['gw']} ({ips[env['gw']]}, gateway). "
        "SLA: Mất dịch vụ hoàn toàn / có cảnh báo CRITICAL (ServiceDown, 5xx, PortUnreachable, HostUnreachable, DNSFailed) -> P1; "
        "chỉ suy giảm độ trễ mức WARNING (HighLatency) chưa sập dịch vụ -> P2; "
        "cảnh báo tài nguyên/lưu trữ chưa gián đoạn khách hàng -> P3; cảnh báo thông tin -> P4."
    )


def _format_alert_lines(rows: List[Dict[str, Any]]) -> List[str]:
    """Gộp cảnh báo trùng lặp (xN) và sắp xếp theo thời gian — giống hệt lúc suy luận thật."""
    rows_sorted = sorted(rows, key=lambda r: str(r.get("timestamp", "")))
    grouped: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for r in rows_sorted:
        key = (
            str(r.get("alert_name", "")),
            str(r.get("instance", "")),
            str(r.get("severity", "")).lower(),
            str(r.get("description", "")),
        )
        if key not in grouped:
            grouped[key] = {"first_ts": str(r.get("timestamp", "")), "count": 1, "row": r}
        else:
            grouped[key]["count"] += 1

    lines: List[str] = []
    for item in list(grouped.values())[:20]:
        r = item["row"]
        cnt = f" (x{item['count']})" if item["count"] > 1 else ""
        lines.append(
            f"- [{item['first_ts']}]{cnt} ({str(r.get('severity', '')).upper()}) "
            f"{r.get('alert_name')} on {r.get('instance')}: {r.get('description')}"
        )
    return lines


def _infer_priority_from_cluster(rows: List[Dict[str, Any]]) -> str:
    """Quy tắc ưu tiên ITIL xác định 100% từ mức độ cảnh báo trong cụm (0% LLM)."""
    severities = {str(r.get("severity", "")).lower() for r in rows}
    names = {str(r.get("alert_name", "")) for r in rows}
    critical_outage_rules = {
        "HTTPServiceDown",
        "HTTP5xxServerError",
        "TCPPortUnreachable",
        "ICMPHostUnreachable",
        "DNSResolutionFailed",
        "ExporterTargetDown",
    }
    if "critical" in severities or bool(names & critical_outage_rules):
        return "P1"
    if "warning" in severities:
        if any("Latency" in n or "Flap" in n or "Memory" in n for n in names):
            return "P2"
        return "P3"
    return "P4"


def _build_docker_target_json(
    scenario: str,
    root_device: str,
    rows: List[Dict[str, Any]],
    env: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    """Tạo đối tượng JSON chuẩn 100% xác định từ Ground Truth & Runbook kỹ thuật."""
    if env is None:
        env = {
            "web": "web-nginx",
            "api": "app-api",
            "db": "postgres-db",
            "cache": "redis-cache",
            "dns": "coredns",
            "gw": "net-gateway",
            "subnet": "172.28.1",
        }
        ips = DOCKER_IP_OF
    else:
        ips = _env_ips(env)

    priority = _infer_priority_from_cluster(rows)
    rb = DOCKER_RUNBOOKS.get(scenario, DOCKER_RUNBOOKS["network_partition"])
    root_ip = ips.get(root_device, "")
    instances = sorted({str(r.get("instance", "")) for r in rows if r.get("instance")})
    if root_device not in instances:
        instances = [root_device] + instances

    alert_names = sorted({str(r.get("alert_name", "")) for r in rows})
    is_warning_only = priority == "P2"

    if is_warning_only:
        rc_desc = (
            f"{root_device} ({root_ip}): Suy giảm hiệu năng / tăng độ trễ kéo dài bắt nguồn từ "
            f"{root_device} ({', '.join(alert_names[:3])}), ảnh hưởng tới {', '.join(instances)}."
        )
        summary = (
            f"Cụm gồm {len(rows)} cảnh báo mức WARNING ({', '.join(alert_names[:3])}) cho thấy "
            f"suy giảm độ trễ bắt nguồn từ {root_device} ({root_ip}), lan truyền sang {', '.join(instances)}. "
            f"Dịch vụ chưa sập hoàn toàn nhưng cần kiểm tra sớm ở mức P2."
        )
    else:
        rc_desc = (
            f"{root_device} ({root_ip}): {rb['title']}, gây chuỗi cảnh báo lan truyền "
            f"({', '.join(alert_names[:4])}) trên {', '.join(instances)}."
        )
        summary = (
            f"Cụm gồm {len(rows)} cảnh báo nghiêm trọng cho thấy {rb['title'].lower()} tại "
            f"{root_device} ({root_ip}), kéo theo lỗi lan truyền ({', '.join(alert_names[:3])}) "
            f"trên các dịch vụ phụ thuộc {', '.join(instances)}."
        )

    steps = [
        s.format(
            db=env["db"],
            db_ip=ips[env["db"]],
            db_port="5432",
            dns=env["dns"],
            dns_ip=ips[env["dns"]],
            cache=env["cache"],
            cache_ip=ips[env["cache"]],
            api=env["api"],
            api_ip=ips[env["api"]],
            web=env["web"],
            web_ip=ips[env["web"]],
            gw=env["gw"],
            gw_ip=ips[env["gw"]],
        )
        for s in rb["remediation"]
    ]

    return {
        "root_cause": rc_desc,
        "priority": priority,
        "affected_services": instances[:6],
        "incident_summary": summary,
        "remediation_steps": steps,
    }


def _build_user_prompt(rows: List[Dict[str, Any]], topo_hint: str) -> str:
    alert_lines = _format_alert_lines(rows)
    return (
        "Phân tích cụm cảnh báo mạng sau đây (đã sắp xếp theo thời gian và gộp trùng lặp) "
        "và trả về JSON gồm: root_cause, priority (P1-P4), affected_services, "
        "incident_summary, remediation_steps.\n\n"
        f"Ngữ cảnh Topology & SLA: {topo_hint}\n\n"
        "Danh sách cảnh báo trong cụm:\n" + "\n".join(alert_lines)
    )


def _remap_real_cluster_to_env(
    rows: List[Dict[str, Any]],
    root_device: str,
    env: Dict[str, str],
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], str]:
    """Entity Randomization: đổi toàn bộ tên container & IP sang hạ tầng Prometheus mới."""
    name_map = {
        "web-nginx": env["web"],
        "app-api": env["api"],
        "postgres-db": env["db"],
        "redis-cache": env["cache"],
        "coredns": env["dns"],
        "net-gateway": env["gw"],
    }
    new_ips = _env_ips(env)
    ip_map = {
        DOCKER_IP_OF[old_name]: new_ips[new_name]
        for old_name, new_name in name_map.items()
    }

    # Dịch thời gian sang một ngày/giờ ngẫu nhiên khác để không học vẹt dấu thời gian
    day_shift = rng.randint(-60, 60)
    sec_shift = rng.randint(0, 86000)

    def shift_ts(ts_str: str) -> str:
        try:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            dt2 = dt + timedelta(days=day_shift, seconds=sec_shift)
            return dt2.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        except Exception:
            return ts_str

    def replace_text(text: str) -> str:
        out = text
        for old_ip, new_ip in ip_map.items():
            out = out.replace(old_ip, new_ip)
        for old_name, new_name in name_map.items():
            out = out.replace(old_name, new_name)
        # Biến thiên nhẹ giá trị độ trễ ms/s nếu có trong mô tả
        out = re.sub(
            r"(\d+\.\d{3})s",
            lambda m: f"{max(0.260, float(m.group(1)) + rng.uniform(-0.18, 0.25)):.3f}s",
            out,
        )
        return out

    remapped: List[Dict[str, Any]] = []
    for r in rows:
        nr = copy.deepcopy(r)
        nr["instance"] = name_map.get(str(r.get("instance", "")), str(r.get("instance", "")))
        nr["description"] = replace_text(str(r.get("description", "")))
        nr["timestamp"] = shift_ts(str(r.get("timestamp", "")))
        remapped.append(nr)

    # Xáo nhẹ thứ tự hoặc bỏ bớt 1 alert dư (nếu cụm >= 5) để tăng đa dạng phân bố cụm
    if len(remapped) >= 5 and rng.random() < 0.45:
        drop_candidates = [i for i, r in enumerate(remapped) if r["instance"] != name_map.get(root_device, root_device)]
        if drop_candidates:
            remapped.pop(rng.choice(drop_candidates))

    return remapped, name_map.get(root_device, root_device)


def _extract_real_clusters(round_names: List[str]) -> List[Dict[str, Any]]:
    """Đọc các cụm HDBSCAN thật từ results/real_runs/round_XX/ kèm Ground Truth."""
    clusters: List[Dict[str, Any]] = []
    runs_dir = Path("results/real_runs")
    for rname in round_names:
        rd = runs_dir / rname
        df = load_real_alerts_with_gt(rd / "alerts.json", rd / "ground_truth.json")
        gt_map = {e["incident_id"]: e for e in json.loads((rd / "ground_truth.json").read_text(encoding="utf-8"))}
        rep = json.loads((rd / "report.json").read_text(encoding="utf-8"))["proposed_system"]
        cmap = {f"cluster_{k}": v for k, v in rep["clusters_map"].items() if k != "-1"}

        for inc in rep.get("incidents", []):
            cid = inc["cluster_id"]
            idxs = cmap.get(cid, [])
            if not idxs:
                continue
            sub = df.iloc[idxs]
            maj_gt, _ = Counter(sub["ground_truth_incident_id"].tolist()).most_common(1)[0]
            ev = gt_map.get(maj_gt)
            if not ev:
                continue
            rows = sub[["timestamp", "alert_name", "severity", "instance", "description"]].to_dict("records")
            clusters.append({
                "round": rname,
                "cluster_id": cid,
                "scenario": ev["scenario"],
                "root_device": ev["root_device"],
                "rows": rows,
                "groq_inc": inc,
            })
    return clusters


def _build_extra_prometheus_p2_p3_p4_examples(envs: List[Dict[str, str]], per_env: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Bổ sung các cụm Prometheus chuẩn ở mức P2/P3/P4 (tài nguyên CPU/RAM/Disk, độ trễ mạng, info) để cân bằng 4 mức P1-P4."""
    samples: List[Dict[str, Any]] = []
    for env in envs:
        ips = _env_ips(env)
        topo = _env_topology_hint(env)
        for _ in range(per_env):
            base_dt = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc) + timedelta(
                days=rng.randint(0, 60), seconds=rng.randint(0, 80000)
            )
            ts = lambda s: (base_dt + timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

            # 1) P2: Nghẽn mạng tại Gateway (HighICMPLatency + HighHTTPLatency mức warning)
            lat_ms = rng.randint(180, 480)
            rows_p2 = [
                {"timestamp": ts(0), "alert_name": "HighICMPLatency", "severity": "warning", "instance": env["gw"],
                 "description": f"Độ trễ ping ICMP tới {ips[env['gw']]} đạt 0.{lat_ms}s (>80ms), dấu hiệu nghẽn mạng hoặc suy hao đường truyền."},
                {"timestamp": ts(4), "alert_name": "HighHTTPLatency", "severity": "warning", "instance": env["web"],
                 "description": f"Thời gian phản hồi HTTP của http://{env['web']}:80/api/health vượt 250ms (hiện tại {lat_ms/1000 + 0.35:.3f}s)."},
                {"timestamp": ts(6), "alert_name": "HighHTTPLatency", "severity": "warning", "instance": env["api"],
                 "description": f"Thời gian phản hồi HTTP của http://{env['api']}:8000/health vượt 250ms (hiện tại {lat_ms/1000 + 0.31:.3f}s)."},
            ]
            target_p2 = _build_docker_target_json("network_latency", env["gw"], rows_p2, env=env)
            samples.append({
                "meta": {"domain": "prometheus_augmented", "scenario": "network_latency", "root_device": env["gw"], "priority": "P2"},
                "messages": [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(rows_p2, topo)},
                    {"role": "assistant", "content": json.dumps(target_p2, ensure_ascii=False)},
                ],
            })

            # 2) P3: Cảnh báo tài nguyên ContainerHighCPU / ContainerHighMemory (chưa gián đoạn dịch vụ)
            res_host = rng.choice([env["api"], env["db"], env["gw"]])
            res_ip = ips[res_host]
            cpu_pct = rng.randint(82, 95)
            mem_pct = rng.randint(80, 92)
            rows_p3 = [
                {"timestamp": ts(0), "alert_name": "ContainerHighCPU", "severity": "warning", "instance": res_host,
                 "description": f"Mức sử dụng CPU của container {res_host} ({res_ip}) đạt {cpu_pct}% vượt ngưỡng 80% trong 60s."},
                {"timestamp": ts(5), "alert_name": "ContainerHighMemory", "severity": "warning", "instance": res_host,
                 "description": f"Bộ nhớ RAM của container {res_host} ({res_ip}) đạt {mem_pct}% giới hạn cgroup, chưa ghi nhận lỗi HTTP 5xx."},
            ]
            target_p3 = {
                "root_cause": f"{res_host} ({res_ip}): Áp lực tài nguyên CPU ({cpu_pct}%) và RAM ({mem_pct}%) tăng cao vượt ngưỡng cảnh báo.",
                "priority": "P3",
                "affected_services": [res_host],
                "incident_summary": f"Container {res_host} ({res_ip}) ghi nhận tải CPU {cpu_pct}% và RAM {mem_pct}% vượt ngưỡng cảnh báo nhưng chưa gây gián đoạn dịch vụ đầu cuối.",
                "remediation_steps": [
                    f"Kiểm tra tiến trình tiêu tốn CPU/RAM trên {res_host} bằng lệnh docker stats {res_host} và top.",
                    f"Rà soát log ứng dụng trên {res_host} để phát hiện truy vấn chậm hoặc vòng lặp bất thường.",
                    f"Cân nhắc mở rộng giới hạn tài nguyên hoặc lên lịch tối ưu hóa trong giờ hành chính.",
                ],
            }
            samples.append({
                "meta": {"domain": "prometheus_augmented", "scenario": "resource_pressure", "root_device": res_host, "priority": "P3"},
                "messages": [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(rows_p3, topo)},
                    {"role": "assistant", "content": json.dumps(target_p3, ensure_ascii=False)},
                ],
            })

            # 3) P4: Cảnh báo thông tin / bảo trì định kỳ (severity=info)
            info_host = rng.choice([env["web"], env["cache"], env["api"]])
            info_ip = ips[info_host]
            rows_p4 = [
                {"timestamp": ts(0), "alert_name": "ConfigReloadNotice", "severity": "info", "instance": info_host,
                 "description": f"Dịch vụ {info_host} ({info_ip}) vừa tải lại cấu hình định kỳ thành công, không ảnh hưởng kết nối."},
                {"timestamp": ts(3), "alert_name": "MetricScrapeJitter", "severity": "info", "instance": info_host,
                 "description": f"Độ trễ thu thập metric Prometheus từ {info_host} ({info_ip}) tăng nhẹ 120ms rồi tự phục hồi."},
            ]
            target_p4 = {
                "root_cause": f"{info_host} ({info_ip}): Sự kiện thông tin tải lại cấu hình và dao động nhẹ độ trễ scrape Prometheus.",
                "priority": "P4",
                "affected_services": [info_host],
                "incident_summary": f"Ghi nhận 2 cảnh báo mức INFO trên {info_host} ({info_ip}) liên quan đến tải lại cấu hình định kỳ, không có tác động dịch vụ.",
                "remediation_steps": [
                    f"Ghi nhận sự kiện vào nhật ký ca trực cho {info_host} ({info_ip}).",
                    "Tiếp tục theo dõi trên bảng giám sát định kỳ, không cần can thiệp khẩn cấp.",
                ],
            }
            samples.append({
                "meta": {"domain": "prometheus_augmented", "scenario": "info_maintenance", "root_device": info_host, "priority": "P4"},
                "messages": [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(rows_p4, topo)},
                    {"role": "assistant", "content": json.dumps(target_p4, ensure_ascii=False)},
                ],
            })
    return samples


def _enterprise_topology_hint(instances: List[str]) -> str:
    relations: List[str] = []
    for _, devices in NETWORK_TOPOLOGY.items():
        if not isinstance(devices, dict):
            continue
        for dev, info in devices.items():
            if dev not in instances:
                continue
            for up in info.get("uplinks", []):
                relations.append(f"{dev} -> uplink: {up}")
            if "uplink_to" in info:
                relations.append(f"{dev} -> uplink: {info['uplink_to']}")
            if "connected_to" in info:
                relations.append(f"{dev} -> switch: {info['connected_to']}")
    topo = "; ".join(relations[:8]) if relations else "Mạng doanh nghiệp nhiều tầng"
    sla = (
        "SLA: Sự cố đứt lõi / mất điện / DDoS / BGP Hijack / sập DNS (ảnh hưởng diện rộng) -> P1; "
        "suy giảm hiệu năng / Port Flapping / Memory Leak / TLS sắp hết hạn / sai luật Firewall -> P2; "
        "đầy ổ đĩa Log / lệch đồng hồ NTP chưa sập dịch vụ chính -> P3; cảnh báo thông tin -> P4."
    )
    return f"{topo}. {sla}"


def _build_enterprise_examples(num_variants: int, seed_offset: int) -> List[Dict[str, Any]]:
    """Tạo mẫu từ 11 kịch bản mạng doanh nghiệp (đồng nhất format với Prometheus + SLA)."""
    examples: List[Dict[str, Any]] = []
    for v in range(num_variants):
        gen = AlertGenerator(seed=seed_offset + v * 23, noise_ratio=0.10)
        for s_name in get_all_scenario_names():
            df = gen.generate_single_scenario(s_name, inject_noise=(v % 2 == 1))
            gold = ENTERPRISE_GOLD_LABELS.get(s_name, {"priority": "P2", "remediation": ["Kiểm tra thiết bị gốc."]})
            root_rows = df[df["is_root_cause"]]
            if root_rows.empty:
                continue
            root_row = root_rows.iloc[0]
            instances = sorted(df["instance"].unique().tolist())
            rows = df[["timestamp", "alert_name", "severity", "instance", "description"]].to_dict("records")
            topo_hint = _enterprise_topology_hint(instances)

            target_json = {
                "root_cause": f"{root_row['instance']}: {root_row['alert_name']} - {root_row['description']}",
                "priority": gold["priority"],
                "affected_services": instances[:6],
                "incident_summary": (
                    f"Sự cố {s_name} bắt nguồn từ {root_row['instance']} ({root_row['alert_name']}), "
                    f"gây lan truyền {len(df) - 1} cảnh báo thứ cấp trên {len(instances)} thiết bị."
                ),
                "remediation_steps": gold["remediation"],
            }
            examples.append({
                "meta": {
                    "domain": "enterprise_11_scenarios",
                    "scenario": s_name,
                    "root_device": str(root_row["instance"]),
                    "priority": gold["priority"],
                },
                "messages": [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(rows, topo_hint)},
                    {"role": "assistant", "content": json.dumps(target_json, ensure_ascii=False)},
                ],
            })
    return examples


def main() -> None:
    rng = random.Random(2026)

    # 1. Tách tuyệt đối Hold-out thật: round_01..04 -> Train seed, round_05..06 -> Test thật 100%
    train_real_clusters = _extract_real_clusters(["round_01", "round_02", "round_03", "round_04"])
    test_real_clusters = _extract_real_clusters(["round_05", "round_06"])

    train_examples: List[Dict[str, Any]] = []
    val_examples: List[Dict[str, Any]] = []
    test_real_examples: List[Dict[str, Any]] = []

    # --- PART A: Cụm thật Docker Lab round_01..04 (36 gốc + 3 biến thể nhẹ = 144 mẫu) ---
    for cl in train_real_clusters:
        # Bản gốc
        target = _build_docker_target_json(cl["scenario"], cl["root_device"], cl["rows"], env=None)
        train_examples.append({
            "meta": {"domain": "docker_lab_real", "round": cl["round"], "cluster_id": cl["cluster_id"],
                     "scenario": cl["scenario"], "root_device": cl["root_device"], "priority": target["priority"]},
            "messages": [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(cl["rows"], DOCKER_LAB_TOPOLOGY)},
                {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
            ],
        })
        # 2 biến thể nhẹ (dịch thời gian + biến thiên nhẹ độ trễ + giữ nguyên ý nghĩa thật)
        for _ in range(2):
            rows_aug = copy.deepcopy(cl["rows"])
            shift_sec = rng.randint(60, 7200)
            for r in rows_aug:
                try:
                    dt = datetime.fromisoformat(str(r["timestamp"]).replace("Z", "+00:00")) + timedelta(seconds=shift_sec)
                    r["timestamp"] = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
                except Exception:
                    pass
                r["description"] = re.sub(
                    r"(\d+\.\d{3})s",
                    lambda m: f"{max(0.260, float(m.group(1)) + rng.uniform(-0.15, 0.20)):.3f}s",
                    str(r["description"]),
                )
            if len(rows_aug) >= 6 and rng.random() < 0.5:
                non_root = [i for i, r in enumerate(rows_aug) if r["instance"] != cl["root_device"]]
                if non_root:
                    rows_aug.pop(rng.choice(non_root))
            t_aug = _build_docker_target_json(cl["scenario"], cl["root_device"], rows_aug, env=None)
            train_examples.append({
                "meta": {"domain": "docker_lab_real_aug", "round": cl["round"], "cluster_id": cl["cluster_id"],
                         "scenario": cl["scenario"], "root_device": cl["root_device"], "priority": t_aug["priority"]},
                "messages": [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(rows_aug, DOCKER_LAB_TOPOLOGY)},
                    {"role": "assistant", "content": json.dumps(t_aug, ensure_ascii=False)},
                ],
            })

    # --- PART B: Entity Randomization trên 10 hạ tầng Prometheus khác (36 * 8 = 288 mẫu + 90 P2/P3/P4 = 378 mẫu) ---
    for cl in train_real_clusters:
        chosen_envs = rng.sample(TRAIN_PROM_ENVIRONMENTS, k=8)
        for env in chosen_envs:
            r_rows, r_root = _remap_real_cluster_to_env(cl["rows"], cl["root_device"], env, rng)
            t_json = _build_docker_target_json(cl["scenario"], r_root, r_rows, env=env)
            train_examples.append({
                "meta": {"domain": "prometheus_entity_rand", "scenario": cl["scenario"],
                         "root_device": r_root, "priority": t_json["priority"]},
                "messages": [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(r_rows, _env_topology_hint(env))},
                    {"role": "assistant", "content": json.dumps(t_json, ensure_ascii=False)},
                ],
            })

    train_examples.extend(_build_extra_prometheus_p2_p3_p4_examples(TRAIN_PROM_ENVIRONMENTS, per_env=3, rng=rng))

    # --- PART C: 11 kịch bản Enterprise Network (35 biến thể * 11 = 385 mẫu Train) ---
    train_examples.extend(_build_enterprise_examples(num_variants=35, seed_offset=100))

    # --- VALIDATION SET (Unseen Multi-Topology & Unseen Enterprise Seeds = 120 mẫu) ---
    # 54 mẫu từ 3 hạ tầng Prometheus MỚI HOÀN TOÀN (18 cụm mẫu * 3 env mới) + 9 mẫu P2/P3/P4 mới = 63 mẫu
    val_seed_clusters = rng.sample(train_real_clusters, k=18)
    for cl in val_seed_clusters:
        for env in VAL_PROM_ENVIRONMENTS:
            r_rows, r_root = _remap_real_cluster_to_env(cl["rows"], cl["root_device"], env, rng)
            t_json = _build_docker_target_json(cl["scenario"], r_root, r_rows, env=env)
            val_examples.append({
                "meta": {"domain": "unseen_prom_topology", "scenario": cl["scenario"],
                         "root_device": r_root, "priority": t_json["priority"]},
                "messages": [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(r_rows, _env_topology_hint(env))},
                    {"role": "assistant", "content": json.dumps(t_json, ensure_ascii=False)},
                ],
            })
    val_examples.extend(_build_extra_prometheus_p2_p3_p4_examples(VAL_PROM_ENVIRONMENTS, per_env=1, rng=rng))
    # + 55 mẫu Enterprise 11 kịch bản với seed hoàn toàn tách biệt (seed_offset=9000)
    val_examples.extend(_build_enterprise_examples(num_variants=5, seed_offset=9000))

    # --- REAL HOLD-OUT TEST SET (18 cụm THẬT 100% nguyên bản từ round_05 + round_06) ---
    for cl in test_real_clusters:
        t_json = _build_docker_target_json(cl["scenario"], cl["root_device"], cl["rows"], env=None)
        groq_inc = cl["groq_inc"]
        test_real_examples.append({
            "meta": {
                "domain": "real_docker_holdout",
                "round": cl["round"],
                "cluster_id": cl["cluster_id"],
                "scenario": cl["scenario"],
                "root_device": cl["root_device"],
                "root_ip": DOCKER_IP_OF.get(cl["root_device"], ""),
                "priority": t_json["priority"],
                "n_alerts": len(cl["rows"]),
                "groq_provider": groq_inc.get("llm_provider", ""),
                "groq_priority": groq_inc.get("priority", ""),
                "groq_root_cause": groq_inc.get("root_cause", ""),
            },
            "messages": [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(cl["rows"], DOCKER_LAB_TOPOLOGY)},
                {"role": "assistant", "content": json.dumps(t_json, ensure_ascii=False)},
            ],
        })

    rng.shuffle(train_examples)
    rng.shuffle(val_examples)

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_dir / "finetune_train_v2.jsonl",
        "val": out_dir / "finetune_val_v2.jsonl",
        "test_real": out_dir / "finetune_test_real_docker.jsonl",
    }
    for key, data in [("train", train_examples), ("val", val_examples), ("test_real", test_real_examples)]:
        with open(paths[key], "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # In thống kê chi tiết để kiểm chứng chất lượng phân bố
    print("=" * 72)
    print("  ĐÃ TẠO BỘ DỮ LIỆU FINE-TUNE V2 (IN-DOMAIN + MULTI-TOPOLOGY, 0% LLM)")
    print("=" * 72)
    for label, data, p in [
        ("TRAIN (In-Domain + EntityRand + Enterprise)", train_examples, paths["train"]),
        ("VAL   (Unseen Prometheus Topos + Enterprise)", val_examples, paths["val"]),
        ("TEST  (100% REAL Docker Lab round_05 + 06)  ", test_real_examples, paths["test_real"]),
    ]:
        prios = Counter(x["meta"]["priority"] for x in data)
        doms = Counter(x["meta"]["domain"] for x in data)
        print(f"  {label}: {len(data):4d} mẫu -> {p}")
        print(f"      Priority : {dict(sorted(prios.items()))}")
        print(f"      Domains  : {dict(doms)}")


if __name__ == "__main__":
    main()
