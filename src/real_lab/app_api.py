# -*- coding: utf-8 -*-
"""
Real Backend API Service for AIOps Docker Lab.
Thực hiện kết nối THẬT tới PostgreSQL, Redis và CoreDNS khi kiểm tra /health,
giúp tạo ra chuỗi lan truyền lỗi (cascading failure) thực tế khi 1 dịch vụ hạ tầng bị sập.
"""

import socket
import time
from flask import Flask, jsonify

app = Flask(__name__)


def _check_tcp(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _check_dns(dns_host: str = "172.28.1.15", dns_port: int = 53, timeout: float = 1.5) -> bool:
    """Gửi gói truy vấn DNS UDP thật (query A record cho api.internal.local) tới CoreDNS."""
    # Gói DNS query chuẩn cho api.internal.local (type A, class IN)
    query = (
        b"\xaa\xbb\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00"
        b"\x03api\x08internal\x05local\x00\x00\x01\x00\x01"
    )
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout)
        sock.sendto(query, (dns_host, dns_port))
        data, _ = sock.recvfrom(512)
        sock.close()
        return len(data) > 12
    except OSError:
        return False


@app.route("/", methods=["GET"])
def root():
    return jsonify({"service": "app-api", "status": "running"}), 200


@app.route("/health", methods=["GET"])
def health():
    t0 = time.monotonic()
    db_ok = _check_tcp("postgres-db", 5432)
    redis_ok = _check_tcp("redis-cache", 6379)
    dns_ok = _check_dns("172.28.1.15", 53)
    elapsed_ms = round((time.monotonic() - t0) * 1000, 1)

    deps = {"postgres": db_ok, "redis": redis_ok, "coredns": dns_ok}
    all_ok = all(deps.values())
    code = 200 if all_ok else 503
    return jsonify({
        "service": "app-api",
        "status": "ok" if all_ok else "degraded",
        "dependencies": deps,
        "latency_ms": elapsed_ms,
    }), code


@app.route("/db-check", methods=["GET"])
def db_check():
    ok = _check_tcp("postgres-db", 5432)
    return jsonify({"dependency": "postgres-db", "reachable": ok}), (200 if ok else 503)


@app.route("/dns-check", methods=["GET"])
def dns_check():
    ok = _check_dns("172.28.1.15", 53)
    return jsonify({"dependency": "coredns", "reachable": ok}), (200 if ok else 503)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
