# -*- coding: utf-8 -*-
"""
Alert Collector Service - Dịch vụ Webhook thu thập cảnh báo từ Alertmanager
==========================================================================

Nhận webhook từ Prometheus Alertmanager, trích xuất các trường thông tin chuẩn
và lưu vào bộ nhớ / file JSON để cung cấp cho Dashboard và Pipeline AIOps.

Receives incoming webhooks from Alertmanager, normalizes fields, and persists
alerts to JSON/memory for consumption by the dashboard and analysis pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, jsonify, request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("AlertCollector")

app = Flask(__name__)

# File lưu trữ dữ liệu cảnh báo trực tiếp
STORAGE_DIR = Path(os.environ.get("STORAGE_DIR", "results"))
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
ALERTS_FILE = STORAGE_DIR / "live_alerts.json"

# In-memory alert cache
COLLECTED_ALERTS: List[Dict[str, Any]] = []


def _load_persisted_alerts() -> None:
    """Nạp các cảnh báo đã lưu trước đó nếu có."""
    global COLLECTED_ALERTS
    if ALERTS_FILE.exists():
        try:
            with open(ALERTS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    COLLECTED_ALERTS = data
                    logger.info("Đã nạp %d cảnh báo từ %s", len(COLLECTED_ALERTS), ALERTS_FILE)
        except Exception as e:
            logger.error("Lỗi khi đọc %s: %s", ALERTS_FILE, e)


def _persist_alerts() -> None:
    """Lưu danh sách cảnh báo ra file JSON."""
    try:
        with open(ALERTS_FILE, "w", encoding="utf-8") as f:
            json.dump(COLLECTED_ALERTS, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error("Lỗi khi ghi %s: %s", ALERTS_FILE, e)


# Khởi tạo nạp dữ liệu ban đầu
_load_persisted_alerts()


@app.route("/health", methods=["GET"])
def health_check():
    """Kiểm tra trạng thái dịch vụ."""
    return jsonify({
        "status": "healthy",
        "service": "alert-collector",
        "stored_alerts_count": len(COLLECTED_ALERTS),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }), 200


@app.route("/webhook", methods=["POST"])
def receive_webhook():
    """
    Điểm tiếp nhận Webhook từ Alertmanager.
    Xử lý payload Alertmanager v4 format.
    """
    try:
        payload = request.get_json(force=True, silent=True)
        if not payload:
            return jsonify({"status": "error", "message": "Invalid or missing JSON payload"}), 400

        incoming_alerts = payload.get("alerts", [])
        logger.info("Nhận webhook chứa %d cảnh báo từ Alertmanager", len(incoming_alerts))

        received_count = 0
        for raw in incoming_alerts:
            labels = raw.get("labels", {})
            annotations = raw.get("annotations", {})

            # Trích xuất các trường chuẩn hoá (hỗ trợ cả Blackbox, cAdvisor, Node Exporter)
            alert_id = f"alert_{uuid.uuid4().hex[:8]}"
            alert_name = labels.get("alertname", "UnknownAlert")
            severity = labels.get("severity", "warning").lower()

            raw_instance = labels.get("name") or labels.get("instance", "unknown-device")
            # Chuẩn hóa IP/URL nội bộ của lab sang tên node gọn gàng (vẫn giữ raw trong labels)
            _IP_MAP = {
                "172.28.1.10": "web-nginx",
                "172.28.1.11": "app-api",
                "172.28.1.12": "postgres-db",
                "172.28.1.13": "redis-cache",
                "172.28.1.14": "net-gateway",
                "172.28.1.15": "coredns",
            }
            instance = str(raw_instance)
            if instance.startswith("http://") or instance.startswith("https://"):
                instance = instance.split("://", 1)[1].split("/", 1)[0].split(":", 1)[0]
            elif ":" in instance:
                host_part = instance.split(":", 1)[0]
                instance = _IP_MAP.get(host_part, host_part)
            else:
                instance = _IP_MAP.get(instance, instance)

            status = raw.get("status", "firing")
            starts_at = raw.get("startsAt", datetime.now(timezone.utc).isoformat())

            description = (
                annotations.get("description")
                or annotations.get("summary")
                or f"{alert_name} on {instance}"
            )

            record = {
                "alert_id": alert_id,
                "timestamp": starts_at,
                "alert_name": alert_name,
                "severity": severity,
                "instance": instance,
                "source": "alertmanager",
                "description": description,
                "labels": json.dumps(labels),
                "status": status,
                "fingerprint": raw.get("fingerprint", ""),
                "received_at": datetime.now(timezone.utc).isoformat(),
            }

            COLLECTED_ALERTS.append(record)
            received_count += 1

        _persist_alerts()
        return jsonify({
            "status": "success",
            "received_count": received_count,
            "total_stored": len(COLLECTED_ALERTS)
        }), 200

    except Exception as exc:
        logger.exception("Lỗi xử lý webhook: %s", exc)
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/alerts", methods=["GET"])
def get_alerts():
    """Lấy toàn bộ danh sách cảnh báo đã thu thập được."""
    limit = request.args.get("limit", default=None, type=int)
    severity_filter = request.args.get("severity", default=None, type=str)

    results = COLLECTED_ALERTS
    if severity_filter:
        results = [a for a in results if a.get("severity", "").lower() == severity_filter.lower()]

    if limit and limit > 0:
        results = results[-limit:]

    return jsonify({
        "total": len(results),
        "alerts": results,
    }), 200


@app.route("/alerts/clear", methods=["POST", "GET"])
def clear_alerts():
    """Xóa sạch bộ nhớ cảnh báo để bắt đầu phiên thử nghiệm mới."""
    global COLLECTED_ALERTS
    cleared_count = len(COLLECTED_ALERTS)
    COLLECTED_ALERTS = []
    _persist_alerts()
    logger.info("Đã xóa toàn bộ %d cảnh báo", cleared_count)
    return jsonify({
        "status": "cleared",
        "cleared_count": cleared_count,
    }), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info("Khởi chạy Alert Collector server trên cổng %d...", port)
    app.run(host="0.0.0.0", port=port, debug=False)

