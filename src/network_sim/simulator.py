# -*- coding: utf-8 -*-
"""
Network Device Simulator - Mô phỏng thiết bị mạng
===================================================
Mô phỏng các thiết bị mạng (router, switch, server, DNS) và expose
Prometheus metrics để hệ thống giám sát có thể thu thập.

Mỗi thiết bị sẽ:
- Tạo metrics giả lập (CPU, memory, network, latency, v.v.)
- Hỗ trợ fault injection qua API
- Expose metrics ở định dạng Prometheus
"""

import os
import time
import random
import threading
import math
from typing import Dict, Any, Optional
from http.server import HTTPServer, BaseHTTPRequestHandler
import json

# Prometheus client
from prometheus_client import (
    Gauge, Counter, Histogram, Info,
    generate_latest, CONTENT_TYPE_LATEST,
    CollectorRegistry
)


# =============================================================================
# Cấu hình từ biến môi trường / Configuration from environment variables
# =============================================================================
DEVICE_TYPE: str = os.environ.get("DEVICE_TYPE", "server")
DEVICE_NAME: str = os.environ.get("DEVICE_NAME", "unknown-device")
METRICS_PORT: int = int(os.environ.get("METRICS_PORT", "9101"))
FAILURE_RATE: float = float(os.environ.get("FAILURE_RATE", "0.03"))
CPU_BASELINE: float = float(os.environ.get("CPU_BASELINE", "30"))
MEMORY_BASELINE: float = float(os.environ.get("MEMORY_BASELINE", "40"))
SERVICE_TYPE: str = os.environ.get("SERVICE_TYPE", "generic")

# Registry riêng để tránh xung đột / Custom registry to avoid conflicts
registry = CollectorRegistry()

# =============================================================================
# Định nghĩa Prometheus Metrics
# =============================================================================
# Thông tin thiết bị / Device information
device_info = Info(
    "network_device",
    "Thông tin thiết bị mạng / Network device information",
    registry=registry
)

# CPU usage (%)
cpu_usage = Gauge(
    "device_cpu_usage_percent",
    "Phần trăm sử dụng CPU / CPU usage percentage",
    ["device", "device_type"],
    registry=registry
)

# Memory usage (%)
memory_usage = Gauge(
    "device_memory_usage_percent",
    "Phần trăm sử dụng bộ nhớ / Memory usage percentage",
    ["device", "device_type"],
    registry=registry
)

# Network bytes in/out
network_bytes_in = Counter(
    "device_network_bytes_received_total",
    "Tổng bytes nhận / Total bytes received",
    ["device", "interface"],
    registry=registry
)

network_bytes_out = Counter(
    "device_network_bytes_transmitted_total",
    "Tổng bytes gửi / Total bytes transmitted",
    ["device", "interface"],
    registry=registry
)

# Network latency (ms)
network_latency = Gauge(
    "device_network_latency_ms",
    "Độ trễ mạng (ms) / Network latency in milliseconds",
    ["device", "target"],
    registry=registry
)

# Packet loss (%)
packet_loss_rate = Gauge(
    "device_packet_loss_percent",
    "Tỷ lệ mất gói tin (%) / Packet loss rate percentage",
    ["device", "interface"],
    registry=registry
)

# Bandwidth utilization (%)
bandwidth_utilization = Gauge(
    "device_bandwidth_utilization_percent",
    "Tỷ lệ sử dụng băng thông (%) / Bandwidth utilization percentage",
    ["device", "interface"],
    registry=registry
)

# Interface status (1 = up, 0 = down)
interface_status = Gauge(
    "device_interface_up",
    "Trạng thái interface (1=up, 0=down) / Interface status",
    ["device", "interface"],
    registry=registry
)

# Disk usage (%) - chỉ cho server / only for servers
disk_usage = Gauge(
    "device_disk_usage_percent",
    "Phần trăm sử dụng ổ đĩa / Disk usage percentage",
    ["device", "mount"],
    registry=registry
)

# HTTP service status (1 = ok, 0 = failed)
service_up = Gauge(
    "device_service_up",
    "Trạng thái dịch vụ (1=up, 0=down) / Service status",
    ["device", "service_type"],
    registry=registry
)

# DNS resolution time (ms)
dns_resolution_time = Gauge(
    "device_dns_resolution_ms",
    "Thời gian phân giải DNS (ms) / DNS resolution time in ms",
    ["device", "query"],
    registry=registry
)

# BGP session state (1 = established, 0 = down)
bgp_session_state = Gauge(
    "device_bgp_session_established",
    "Trạng thái phiên BGP (1=established, 0=down) / BGP session state",
    ["device", "peer"],
    registry=registry
)

# Error rate
error_rate = Gauge(
    "device_error_rate_percent",
    "Tỷ lệ lỗi (%) / Error rate percentage",
    ["device", "service_type"],
    registry=registry
)

# Certificate expiry days
cert_expiry_days = Gauge(
    "device_certificate_expiry_days",
    "Số ngày còn lại của chứng chỉ / Certificate expiry in days",
    ["device", "domain"],
    registry=registry
)

# Uptime
device_uptime = Gauge(
    "device_uptime_seconds",
    "Thời gian hoạt động (giây) / Device uptime in seconds",
    ["device"],
    registry=registry
)

# Request counter - chỉ cho server
request_total = Counter(
    "device_http_requests_total",
    "Tổng số HTTP requests / Total HTTP requests",
    ["device", "method", "status"],
    registry=registry
)


# =============================================================================
# Trạng thái thiết bị / Device State
# =============================================================================
class DeviceState:
    """Quản lý trạng thái và fault injection của thiết bị mô phỏng."""

    def __init__(self) -> None:
        self.is_down: bool = False
        self.high_cpu: bool = False
        self.high_memory: bool = False
        self.high_latency: bool = False
        self.packet_loss: bool = False
        self.interface_down: str = ""  # Tên interface bị down
        self.disk_full: bool = False
        self.service_down: bool = False
        self.dns_fail: bool = False
        self.bgp_down: bool = False
        self.high_error_rate: bool = False
        self.cert_expiring: bool = False
        self.high_bandwidth: bool = False
        self.start_time: float = time.time()
        self.fault_start_time: Optional[float] = None
        self.fault_duration: float = 0.0  # Thời gian fault tự động hết (giây)

    def inject_fault(self, fault_type: str, duration: float = 300.0) -> str:
        """Inject một fault vào thiết bị / Inject a fault into the device."""
        self.fault_start_time = time.time()
        self.fault_duration = duration

        fault_map = {
            "down": "is_down",
            "high_cpu": "high_cpu",
            "high_memory": "high_memory",
            "high_latency": "high_latency",
            "packet_loss": "packet_loss",
            "interface_down": "interface_down",
            "disk_full": "disk_full",
            "service_down": "service_down",
            "dns_fail": "dns_fail",
            "bgp_down": "bgp_down",
            "high_error_rate": "high_error_rate",
            "cert_expiring": "cert_expiring",
            "high_bandwidth": "high_bandwidth",
        }

        if fault_type in fault_map:
            attr = fault_map[fault_type]
            if attr == "interface_down":
                self.interface_down = "eth0"
            else:
                setattr(self, attr, True)
            return f"Fault '{fault_type}' injected into {DEVICE_NAME} for {duration}s"
        return f"Unknown fault type: {fault_type}"

    def clear_faults(self) -> str:
        """Xóa tất cả faults / Clear all injected faults."""
        self.is_down = False
        self.high_cpu = False
        self.high_memory = False
        self.high_latency = False
        self.packet_loss = False
        self.interface_down = ""
        self.disk_full = False
        self.service_down = False
        self.dns_fail = False
        self.bgp_down = False
        self.high_error_rate = False
        self.cert_expiring = False
        self.high_bandwidth = False
        self.fault_start_time = None
        return f"All faults cleared on {DEVICE_NAME}"

    def check_auto_clear(self) -> None:
        """Tự động xóa faults sau khi hết thời gian / Auto-clear expired faults."""
        if (self.fault_start_time is not None
                and self.fault_duration > 0
                and time.time() - self.fault_start_time > self.fault_duration):
            self.clear_faults()

    def check_random_fault(self) -> None:
        """Mô phỏng lỗi ngẫu nhiên / Simulate random faults."""
        if random.random() < FAILURE_RATE / 100:  # Rất hiếm
            fault_types = ["high_cpu", "high_memory", "high_latency",
                           "packet_loss", "high_error_rate"]
            fault = random.choice(fault_types)
            self.inject_fault(fault, duration=random.uniform(60, 180))


# Trạng thái toàn cục / Global state
state = DeviceState()


# =============================================================================
# Cập nhật metrics / Update metrics
# =============================================================================
def update_metrics() -> None:
    """Cập nhật tất cả Prometheus metrics dựa trên trạng thái hiện tại."""
    state.check_auto_clear()
    state.check_random_fault()

    t = time.time()
    # Thêm biến thiên tự nhiên / Add natural variation
    noise = math.sin(t / 60) * 5 + random.gauss(0, 2)

    # --- CPU ---
    if state.is_down:
        cpu_val = 0.0
    elif state.high_cpu:
        cpu_val = min(100.0, 85 + random.uniform(0, 15))
    else:
        cpu_val = max(0.0, min(100.0, CPU_BASELINE + noise))
    cpu_usage.labels(device=DEVICE_NAME, device_type=DEVICE_TYPE).set(round(cpu_val, 2))

    # --- Memory ---
    if state.is_down:
        mem_val = 0.0
    elif state.high_memory:
        mem_val = min(100.0, 88 + random.uniform(0, 12))
    else:
        mem_val = max(0.0, min(100.0, MEMORY_BASELINE + noise * 0.5))
    memory_usage.labels(device=DEVICE_NAME, device_type=DEVICE_TYPE).set(round(mem_val, 2))

    # --- Network interfaces ---
    interfaces = ["eth0", "eth1"] if DEVICE_TYPE in ("router", "switch") else ["eth0"]
    for iface in interfaces:
        # Interface status
        if state.is_down or state.interface_down == iface:
            interface_status.labels(device=DEVICE_NAME, interface=iface).set(0)
        else:
            interface_status.labels(device=DEVICE_NAME, interface=iface).set(1)

        # Network bytes (tăng dần / incrementing)
        if not state.is_down:
            bytes_in = random.uniform(50000, 500000)
            bytes_out = random.uniform(30000, 300000)
            network_bytes_in.labels(device=DEVICE_NAME, interface=iface).inc(bytes_in)
            network_bytes_out.labels(device=DEVICE_NAME, interface=iface).inc(bytes_out)

        # Packet loss
        if state.packet_loss:
            pl_val = random.uniform(6, 25)
        elif state.is_down:
            pl_val = 100.0
        else:
            pl_val = random.uniform(0, 0.5)
        packet_loss_rate.labels(device=DEVICE_NAME, interface=iface).set(round(pl_val, 2))

        # Bandwidth utilization
        if state.high_bandwidth:
            bw_val = random.uniform(91, 99)
        elif state.is_down:
            bw_val = 0.0
        else:
            bw_val = random.uniform(10, 60)
        bandwidth_utilization.labels(device=DEVICE_NAME, interface=iface).set(round(bw_val, 2))

    # --- Latency ---
    targets = ["gateway", "upstream"]
    for target in targets:
        if state.high_latency:
            lat_val = random.uniform(120, 500)
        elif state.is_down:
            lat_val = 9999.0
        else:
            lat_val = random.uniform(1, 30)
        network_latency.labels(device=DEVICE_NAME, target=target).set(round(lat_val, 2))

    # --- Disk usage (chỉ cho server / only for servers) ---
    if DEVICE_TYPE == "server":
        mounts = ["/", "/data"]
        for mount in mounts:
            if state.disk_full:
                disk_val = random.uniform(96, 99)
            else:
                disk_val = random.uniform(30, 65)
            disk_usage.labels(device=DEVICE_NAME, mount=mount).set(round(disk_val, 2))

    # --- Service status ---
    if state.is_down or state.service_down:
        service_up.labels(device=DEVICE_NAME, service_type=SERVICE_TYPE).set(0)
    else:
        service_up.labels(device=DEVICE_NAME, service_type=SERVICE_TYPE).set(1)

    # --- DNS (chỉ cho DNS server) ---
    if DEVICE_TYPE == "dns" or SERVICE_TYPE == "dns":
        queries = ["example.com", "internal.local"]
        for query in queries:
            if state.dns_fail:
                dns_resolution_time.labels(device=DEVICE_NAME, query=query).set(9999.0)
            elif state.is_down:
                dns_resolution_time.labels(device=DEVICE_NAME, query=query).set(9999.0)
            else:
                dns_resolution_time.labels(device=DEVICE_NAME, query=query).set(
                    round(random.uniform(1, 20), 2)
                )

    # --- BGP (chỉ cho router) ---
    if DEVICE_TYPE == "router":
        peers = ["10.0.0.1", "10.0.0.2"]
        for peer in peers:
            if state.bgp_down or state.is_down:
                bgp_session_state.labels(device=DEVICE_NAME, peer=peer).set(0)
            else:
                bgp_session_state.labels(device=DEVICE_NAME, peer=peer).set(1)

    # --- Error rate ---
    if state.high_error_rate:
        err_val = random.uniform(6, 20)
    elif state.is_down:
        err_val = 100.0
    else:
        err_val = random.uniform(0, 1.5)
    error_rate.labels(device=DEVICE_NAME, service_type=SERVICE_TYPE).set(round(err_val, 2))

    # --- Certificate expiry ---
    if state.cert_expiring:
        cert_expiry_days.labels(device=DEVICE_NAME, domain=f"{DEVICE_NAME}.local").set(
            random.randint(1, 5)
        )
    else:
        cert_expiry_days.labels(device=DEVICE_NAME, domain=f"{DEVICE_NAME}.local").set(
            random.randint(30, 365)
        )

    # --- Uptime ---
    uptime_val = time.time() - state.start_time if not state.is_down else 0
    device_uptime.labels(device=DEVICE_NAME).set(round(uptime_val, 0))

    # --- HTTP requests (chỉ cho server) ---
    if DEVICE_TYPE == "server" and not state.is_down:
        for _ in range(random.randint(1, 10)):
            method = random.choice(["GET", "POST", "PUT"])
            status_code = random.choices(
                ["200", "201", "400", "404", "500"],
                weights=[70, 10, 5, 10, 5] if not state.high_error_rate else [30, 5, 15, 20, 30],
            )[0]
            request_total.labels(device=DEVICE_NAME, method=method, status=status_code).inc()


# =============================================================================
# HTTP Handler cho metrics và fault injection API
# =============================================================================
class MetricsHandler(BaseHTTPRequestHandler):
    """HTTP handler phục vụ metrics Prometheus và API fault injection."""

    def log_message(self, format: str, *args: Any) -> None:
        """Giảm log noise / Suppress default logging."""
        pass

    def do_GET(self) -> None:
        """Xử lý GET requests."""
        if self.path == "/metrics":
            # Cập nhật metrics trước khi trả về / Update metrics before responding
            update_metrics()
            output = generate_latest(registry)
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.end_headers()
            self.wfile.write(output)

        elif self.path == "/health":
            status = {"device": DEVICE_NAME, "type": DEVICE_TYPE, "status": "down" if state.is_down else "up"}
            self.send_response(200 if not state.is_down else 503)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(status).encode())

        elif self.path == "/status":
            status_data = {
                "device": DEVICE_NAME,
                "type": DEVICE_TYPE,
                "service_type": SERVICE_TYPE,
                "is_down": state.is_down,
                "faults": {
                    "high_cpu": state.high_cpu,
                    "high_memory": state.high_memory,
                    "high_latency": state.high_latency,
                    "packet_loss": state.packet_loss,
                    "interface_down": state.interface_down,
                    "disk_full": state.disk_full,
                    "service_down": state.service_down,
                    "dns_fail": state.dns_fail,
                    "bgp_down": state.bgp_down,
                    "high_error_rate": state.high_error_rate,
                    "cert_expiring": state.cert_expiring,
                    "high_bandwidth": state.high_bandwidth,
                },
                "uptime": time.time() - state.start_time,
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(status_data, indent=2).encode())

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        """Xử lý POST requests - fault injection."""
        if self.path == "/fault/inject":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode()
            try:
                data = json.loads(body)
                fault_type = data.get("fault_type", "")
                duration = float(data.get("duration", 300))
                result = state.inject_fault(fault_type, duration)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"result": result}).encode())
            except (json.JSONDecodeError, ValueError) as e:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode())

        elif self.path == "/fault/clear":
            result = state.clear_faults()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"result": result}).encode())

        else:
            self.send_response(404)
            self.end_headers()


# =============================================================================
# Main - Khởi động simulator
# =============================================================================
def main() -> None:
    """Khởi động Network Device Simulator."""
    # Đặt thông tin thiết bị / Set device information
    device_info.info({
        "device_name": DEVICE_NAME,
        "device_type": DEVICE_TYPE,
        "service_type": SERVICE_TYPE,
        "metrics_port": str(METRICS_PORT),
    })

    print(f"[{DEVICE_NAME}] Starting network device simulator...")
    print(f"  Type: {DEVICE_TYPE}")
    print(f"  Service: {SERVICE_TYPE}")
    print(f"  Metrics port: {METRICS_PORT}")
    print(f"  Failure rate: {FAILURE_RATE}")
    print(f"  CPU baseline: {CPU_BASELINE}%")
    print(f"  Memory baseline: {MEMORY_BASELINE}%")

    # Khởi động HTTP server cho metrics
    server = HTTPServer(("0.0.0.0", METRICS_PORT), MetricsHandler)
    print(f"[{DEVICE_NAME}] Metrics server running on port {METRICS_PORT}")

    # Chạy server
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[{DEVICE_NAME}] Shutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
