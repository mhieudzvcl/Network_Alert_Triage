# -*- coding: utf-8 -*-
"""
Fault Injection & Chaos Engineering - Kịch bản gieo lỗi trong môi trường Lab
===========================================================================

Điều khiển việc gieo các sự cố có chủ đích (Fault Injection) vào môi trường lab:
- Gieo lỗi mạng (đứt link, packet drop, latency).
- Gieo lỗi máy chủ (quá tải CPU/RAM, sập tiến trình, đầy đĩa).
- Kiểm tra số lượng alert phát sinh trên Prometheus / Alertmanager.
- Phục hồi hệ thống về trạng thái bình thường (Cleanup).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any, Dict, List, Optional
import urllib.request
import urllib.error

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FaultInjector")

# Danh sách ánh xạ các kịch bản sang thiết bị và loại lỗi của simulator trong docker-compose.yml
LAB_FAULT_MAPPING = {
    "core_router_link_down": {
        "device": "router-01",
        "port": 9101,
        "fault_type": "interface_down",
        "duration": 300,
        "description": "Làm sập interface mạng chính trên Core Router (router-01)",
    },
    "switch_port_flapping": {
        "device": "switch-01",
        "port": 9102,
        "fault_type": "packet_loss",
        "duration": 300,
        "description": "Gây mất gói và chập chờn cổng trên Switch (switch-01)",
    },
    "ddos_traffic_flood": {
        "device": "server-01",
        "port": 9103,
        "fault_type": "high_cpu",
        "duration": 300,
        "description": "Tạo tải CPU và băng thông cực đại mô phỏng tấn công DDoS (server-01)",
    },
    "dns_service_failure": {
        "device": "dns-01",
        "port": 9105,
        "fault_type": "dns_fail",
        "duration": 300,
        "description": "Đình chỉ phân giải DNS gây timeout diện rộng (dns-01)",
    },
    "memory_leak_oom": {
        "device": "server-02",
        "port": 9104,
        "fault_type": "high_memory",
        "duration": 300,
        "description": "Rò rỉ bộ nhớ dẫn tới cạn kiệt RAM trên DB Server (server-02)",
    },
    "bgp_session_down": {
        "device": "router-01",
        "port": 9101,
        "fault_type": "bgp_down",
        "duration": 300,
        "description": "Làm mất kết nối peering BGP biên (router-01)",
    },
    "disk_space_exhaustion": {
        "device": "server-02",
        "port": 9104,
        "fault_type": "disk_full",
        "duration": 300,
        "description": "Làm đầy dung lượng ổ cứng (server-02)",
    },
}


def send_http_post(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Gửi HTTP POST request đơn giản bằng thư viện chuẩn urllib."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        resp_data = response.read().decode("utf-8")
        return json.loads(resp_data)


def inject_scenario(scenario_name: str, host: str = "localhost") -> bool:
    """Gieo lỗi cho một kịch bản xác định."""
    info = LAB_FAULT_MAPPING.get(scenario_name)
    if not info:
        logger.error("Kịch bản '%s' không có cấu hình ánh xạ lab.", scenario_name)
        return False

    url = f"http::{host}:{info['port']}/fault/inject"
    # fix protocol string
    url = f"http://{host}:{info['port']}/fault/inject"
    payload = {
        "fault_type": info["fault_type"],
        "duration": info["duration"],
    }

    logger.info("Đang gieo lỗi vào %s (Port %d): %s", info["device"], info["port"], info["description"])
    try:
        res = send_http_post(url, payload)
        logger.info("Kết quả: %s", res)
        return True
    except Exception as e:
        logger.warning(
            "Không thể kết nối đến thiết bị lab tại %s: %s "
            "(Hãy đảm bảo docker compose up đang chạy hoặc dùng dữ liệu mô phỏng AlertGenerator)",
            url, e
        )
        return False


def clear_all_faults(host: str = "localhost") -> None:
    """Xóa toàn bộ lỗi trên tất cả thiết bị lab mô phỏng."""
    logger.info("Đang phục hồi toàn bộ thiết bị lab về trạng thái bình thường...")
    for s_name, info in LAB_FAULT_MAPPING.items():
        url = f"http://{host}:{info['port']}/fault/clear"
        try:
            send_http_post(url, {})
            logger.info("Đã xóa lỗi trên: %s", info["device"])
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="AIOps Fault Injector for Lab Environment")
    parser.add_argument(
        "--action",
        choices=["inject", "clear", "list"],
        default="inject",
        help="Hành động thực hiện (inject: gieo lỗi, clear: phục hồi, list: xem kịch bản)",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="core_router_link_down",
        help="Tên kịch bản lỗi cần gieo",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Địa chỉ máy chủ lab",
    )

    args = parser.parse_args()

    if args.action == "list":
        print("\nDANH SÁCH CÁC KỊCH BẢN GIEO LỖI LAB HỖ TRỢ:")
        print("=" * 65)
        for k, v in LAB_FAULT_MAPPING.items():
            print(f"• {k:<25} -> {v['device']} ({v['fault_type']}): {v['description']}")
        print("=" * 65)
        return

    if args.action == "clear":
        clear_all_faults(args.host)
        return

    if args.action == "inject":
        inject_scenario(args.scenario, args.host)


if __name__ == "__main__":
    main()

