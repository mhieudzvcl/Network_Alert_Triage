# -*- coding: utf-8 -*-
"""
Real Infrastructure Fault Injector — Gieo lỗi THẬT vào hạ tầng Docker/Linux
===========================================================================

KHÔNG sinh dữ liệu giả lập bằng script Python!
Script này thực thi lệnh hệ thống thật (`docker stop`, `docker network disconnect`,
`tc qdisc netem`, `stress-ng`) lên các container dịch vụ thật (PostgreSQL, CoreDNS,
Redis, Nginx, app-api, net-gateway), để Prometheus & Alertmanager tự phát hiện và
gửi cảnh báo thật về `results/live_alerts.json`.

Đồng thời ghi lại mốc thời gian gieo lỗi thật vào `results/live_ground_truth.json`
để tính toán Ground Truth khách quan (Incident Recall, ARI, NMI).

Cách dùng:
    python scripts/inject_real_fault.py --action list
    python scripts/inject_real_fault.py --action inject --scenario db_outage --duration 45
    python scripts/inject_real_fault.py --action run-suite --duration 35 --cooldown 25
    python scripts/inject_real_fault.py --action restore
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

GROUND_TRUTH_FILE = Path("results/live_ground_truth.json")
COLLECTOR_URL = "http://localhost:5000"

REAL_FAULTS: Dict[str, Dict[str, Any]] = {
    "db_outage": {
        "title": "PostgreSQL Database Outage",
        "root_device": "postgres-db",
        "description": "Dừng container PostgreSQL thật -> gây lỗi dây chuyền lên app-api và web-nginx (HTTP 503 + TCP 5432 + ICMP)",
        "inject_cmd": ["docker", "stop", "postgres-db"],
        "restore_cmd": ["docker", "start", "postgres-db"],
    },
    "dns_outage": {
        "title": "CoreDNS Service Failure",
        "root_device": "coredns",
        "description": "Dừng máy chủ CoreDNS thật -> gây DNSResolutionFailed + ICMP unreachable + HTTP 503 trên app-api & web-nginx",
        "inject_cmd": ["docker", "stop", "coredns"],
        "restore_cmd": ["docker", "start", "coredns"],
    },
    "cache_outage": {
        "title": "Redis Cache Outage",
        "root_device": "redis-cache",
        "description": "Dừng container Redis thật -> gây TCPPortUnreachable (6379) + HTTP 503 degraded trên app-api & web-nginx",
        "inject_cmd": ["docker", "stop", "redis-cache"],
        "restore_cmd": ["docker", "start", "redis-cache"],
    },
    "network_partition": {
        "title": "Backend API Network Partition (Link Down)",
        "root_device": "app-api",
        "description": "Ngắt card mạng Docker thật của app-api khỏi monitoring-net -> gây ICMP down + HTTP down + Nginx 502 Bad Gateway",
        "inject_cmd": ["docker", "network", "disconnect", "project_monitoring-net", "app-api"],
        "restore_cmd": ["docker", "network", "connect", "--ip", "172.28.1.11", "project_monitoring-net", "app-api"],
    },
    "network_latency": {
        "title": "Gateway Network Congestion (tc netem delay & packet loss)",
        "root_device": "net-gateway",
        "description": "Tiêm độ trễ 250ms + mất gói 20% bằng Linux kernel tc netem trên net-gateway -> gây HighICMPLatency",
        "inject_cmd": [
            "docker", "exec", "net-gateway",
            "tc", "qdisc", "replace", "dev", "eth0", "root", "netem", "delay", "250ms", "loss", "20%",
        ],
        "restore_cmd": [
            "docker", "exec", "net-gateway",
            "tc", "qdisc", "del", "dev", "eth0", "root",
        ],
    },
    "web_outage": {
        "title": "Nginx Reverse Proxy Outage",
        "root_device": "web-nginx",
        "description": "Dừng container Nginx thật -> Blackbox probe HTTP/TCP/ICMP tới web-nginx thất bại (không lan xuống tầng dưới)",
        "inject_cmd": ["docker", "stop", "web-nginx"],
        "restore_cmd": ["docker", "start", "web-nginx"],
    },
    "cpu_stress": {
        "title": "Gateway CPU Saturation (stress-ng)",
        "root_device": "net-gateway",
        "description": "Chạy stress-ng đốt 100% CPU thật trong container net-gateway -> cAdvisor kích hoạt ContainerHighCPU",
        "inject_cmd": ["docker", "exec", "-d", "net-gateway", "stress-ng", "--cpu", "2", "--timeout", "45s"],
        "restore_cmd": ["docker", "exec", "net-gateway", "pkill", "-f", "stress-ng"],
    },
    "memory_stress": {
        "title": "Gateway Memory Pressure (stress-ng RAM)",
        "root_device": "net-gateway",
        "description": "Cấp phát 195MB/256MB RAM thật trong container net-gateway -> cAdvisor kích hoạt ContainerHighMemory",
        "inject_cmd": [
            "docker", "exec", "-d", "net-gateway",
            "stress-ng", "--vm", "1", "--vm-bytes", "195M", "--vm-keep", "--timeout", "45s",
        ],
        "restore_cmd": ["docker", "exec", "net-gateway", "pkill", "-f", "stress-ng"],
    },
}


def _find_monitoring_network() -> str:
    """Tự động dò tên mạng Docker monitoring-net thực tế (vì Docker Compose thêm prefix tên thư mục)."""
    proc = subprocess.run(
        ["docker", "network", "ls", "--format", "{{.Name}}"],
        capture_output=True, text=True, check=False,
    )
    for line in proc.stdout.splitlines():
        if line.strip().endswith("monitoring-net"):
            return line.strip()
    return "project_monitoring-net"


def _run(cmd: List[str], ignore_error: bool = False) -> bool:
    net_name = _find_monitoring_network()
    resolved = [net_name if c == "project_monitoring-net" else c for c in cmd]
    print(f"  $ {' '.join(resolved)}")
    proc = subprocess.run(resolved, capture_output=True, text=True)
    if proc.returncode != 0:
        if not ignore_error:
            print(f"  [WARN] exit={proc.returncode}: {proc.stderr.strip()}")
        return False
    return True


def _record_ground_truth(entry: Dict[str, Any]) -> None:
    GROUND_TRUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    if GROUND_TRUTH_FILE.exists():
        try:
            records = json.loads(GROUND_TRUTH_FILE.read_text(encoding="utf-8"))
        except Exception:
            records = []
    records.append(entry)
    GROUND_TRUTH_FILE.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def _clear_collector() -> None:
    try:
        urllib.request.urlopen(f"{COLLECTOR_URL}/alerts/clear", timeout=5).read()
        print("[OK] Đã xóa bộ đệm cảnh báo cũ trên alert-collector.")
    except Exception as e:
        print(f"[WARN] Không gọi được {COLLECTOR_URL}/alerts/clear: {e}")
    if GROUND_TRUTH_FILE.exists():
        GROUND_TRUTH_FILE.unlink()


def inject_one(scenario: str, duration: int, auto_restore: bool = True) -> None:
    if scenario not in REAL_FAULTS:
        raise ValueError(f"Kịch bản '{scenario}' không tồn tại. Hợp lệ: {list(REAL_FAULTS.keys())}")

    info = REAL_FAULTS[scenario]
    print(f"\n>>> GIEO SỰ CỐ THẬT: {scenario} ({info['title']})")
    print(f"    Mô tả: {info['description']}")

    started_at = datetime.now(timezone.utc).isoformat()
    _run(info["inject_cmd"])
    print(f"    Đang giữ sự cố trong {duration}s để Prometheus + Alertmanager phát hiện và gửi cảnh báo thật...")
    time.sleep(duration)
    ended_at = datetime.now(timezone.utc).isoformat()

    _record_ground_truth({
        "incident_id": f"REAL-{scenario.upper()}-{int(time.time())}",
        "scenario": scenario,
        "title": info["title"],
        "root_device": info["root_device"],
        "started_at": started_at,
        "ended_at": ended_at,
    })

    if auto_restore:
        print(f"<<< KHÔI PHỤC SỰ CỐ: {scenario}")
        _run(info["restore_cmd"], ignore_error=True)


def restore_all() -> None:
    print(">>> Khôi phục toàn bộ dịch vụ lab về trạng thái bình thường...")
    for name, info in REAL_FAULTS.items():
        _run(info["restore_cmd"], ignore_error=True)
    print("[OK] Đã khôi phục xong.")


def run_suite(scenarios: List[str], duration: int, cooldown: int, clear_first: bool) -> None:
    if clear_first:
        _clear_collector()
    print("=" * 72)
    print(f"  CHẠY CHUỖI GIEO LỖI THẬT TRÊN DOCKER LAB ({len(scenarios)} sự cố)")
    print("=" * 72)
    for idx, sc in enumerate(scenarios, 1):
        print(f"\n[{idx}/{len(scenarios)}] Bắt đầu kịch bản: {sc}")
        inject_one(sc, duration=duration, auto_restore=True)
        if idx < len(scenarios):
            print(f"    Đang chờ hạ nhiệt (cooldown) {cooldown}s để Prometheus chuyển về trạng thái sạch...")
            time.sleep(cooldown)

    try:
        resp = urllib.request.urlopen(f"{COLLECTOR_URL}/alerts", timeout=5).read().decode("utf-8")
        total = json.loads(resp).get("total", 0)
        print(f"\n[DONE] Thu thập thành công {total} cảnh báo THẬT tại results/live_alerts.json!")
        print(f"       Ground Truth đã lưu tại: {GROUND_TRUTH_FILE}")
    except Exception as e:
        print(f"\n[DONE] Hoàn tất gieo lỗi. Kiểm tra results/live_alerts.json ({e})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Docker/Linux Fault Injector (No synthetic scripts)")
    parser.add_argument("--action", choices=["list", "inject", "restore", "run-suite"], default="list")
    parser.add_argument("--scenario", type=str, default="db_outage")
    parser.add_argument("--duration", type=int, default=35, help="Thời gian giữ lỗi (giây)")
    parser.add_argument("--cooldown", type=int, default=25, help="Thời gian nghỉ giữa 2 lỗi (giây)")
    parser.add_argument("--no-clear", action="store_true", help="Không xóa alerts cũ trước khi chạy run-suite")
    args = parser.parse_args()

    if args.action == "list":
        print("\nDANH SÁCH SỰ CỐ HẠ TẦNG THẬT (DOCKER / LINUX KERNEL):")
        print("=" * 78)
        for k, v in REAL_FAULTS.items():
            print(f"• {k:<18} | Root: {v['root_device']:<12} | {v['description']}")
        print("=" * 78)
    elif args.action == "restore":
        restore_all()
    elif args.action == "inject":
        inject_one(args.scenario, duration=args.duration, auto_restore=True)
    elif args.action == "run-suite":
        default_suite = ["db_outage", "dns_outage", "cache_outage", "network_partition", "network_latency", "cpu_stress"]
        run_suite(default_suite, duration=args.duration, cooldown=args.cooldown, clear_first=(not args.no_clear))


if __name__ == "__main__":
    main()
