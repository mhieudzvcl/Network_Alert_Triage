# -*- coding: utf-8 -*-
"""
Prepare Fine-Tuning Dataset for LLM (LoRA / SFT / Gemini Tuning)
================================================================

Tạo tập dữ liệu huấn luyện (Instruction Tuning JSONL) từ các kịch bản sự cố
để tinh chỉnh (Fine-tune) mô hình LLM (ví dụ Qwen2.5-3B / Llama-3.2-3B bằng
Unsloth/PEFT LoRA trên Google Colab miễn phí, hoặc Gemini Tuning trên AI Studio).

Output:
    - results/finetune_train.jsonl (80% mẫu huấn luyện - chat/messages format)
    - results/finetune_val.jsonl   (20% mẫu kiểm định)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data_generator.alert_generator import AlertGenerator
from src.data_generator.fault_scenarios import FAULT_SCENARIOS, NETWORK_TOPOLOGY, get_all_scenario_names
from src.llm.prompts import SYSTEM_PROMPT


SCENARIO_GOLD_LABELS: Dict[str, Dict[str, Any]] = {
    "Core Router Link Down": {
        "priority": "P1",
        "remediation": [
            "Kiểm tra trạng thái vật lý cổng Gi0/0/0 trên core-router-01 (show interfaces).",
            "Xác minh định tuyến BGP/OSPF chuyển sang tuyến dự phòng core-router-02.",
            "Kiểm tra cáp quang/module SFP tại rack-A1 và khôi phục kết nối uplink.",
        ],
    },
    "DDoS Traffic Flood": {
        "priority": "P1",
        "remediation": [
            "Kích hoạt chính sách giới hạn tốc độ (rate-limiting) và lọc lưu lượng bất thường tại edge-router.",
            "Bật blackhole routing hoặc chuyển hướng qua scrub center cho IP đích bị tấn công.",
            "Theo dõi mức sử dụng CPU và băng thông trên web-server-01 và lb-server-01.",
        ],
    },
    "DNS Service Failure": {
        "priority": "P1",
        "remediation": [
            "Kiểm tra trạng thái dịch vụ CoreDNS trên dns-server-01 (systemctl status coredns).",
            "Xác minh truy vấn DNS dự phòng đã chuyển sang dns-server-02.",
            "Khởi động lại tiến trình CoreDNS và kiểm tra log lỗi cấu hình zone.",
        ],
    },
    "Switch Port Flapping": {
        "priority": "P2",
        "remediation": [
            "Kiểm tra log giao diện cổng trunk trên switch-01 và trạng thái STP.",
            "Tạm thời cô lập (shutdown) cổng bị chập chờn để ổn định bảng MAC/OSPF.",
            "Kiểm tra đầu nối cáp và suy hao quang tại rack-A1.",
        ],
    },
    "Power Supply Failure": {
        "priority": "P1",
        "remediation": [
            "Kiểm tra nguồn PDU và UPS tại rack bị mất điện.",
            "Xác minh các dịch vụ dự phòng ở rack khác đã tiếp nhận tải.",
            "Khởi động lại các máy chủ theo thứ tự ưu tiên sau khi khôi phục nguồn.",
        ],
    },
    "Memory Leak on Application Server": {
        "priority": "P2",
        "remediation": [
            "Thu thập heap dump của tiến trình ứng dụng trên app-server-01 trước khi restart.",
            "Khởi động lại dịch vụ API để giải phóng bộ nhớ và khôi phục phục vụ.",
            "Giám sát biểu đồ RAM và giới hạn memory cgroup/JVM heap.",
        ],
    },
    "Certificate Expiry": {
        "priority": "P2",
        "remediation": [
            "Kiểm tra thời hạn chứng chỉ TLS trên lb-server-01 và web-server-01.",
            "Gia hạn và triển khai chứng chỉ mới qua certbot/ACME.",
            "Tải lại cấu hình Nginx/HAProxy và xác minh kết nối HTTPS.",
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
            "Kiểm tra dung lượng phân vùng /var/log và Elasticsearch indices trên log-server-01.",
            "Xoá hoặc nén các tệp log cũ quá hạn lưu trữ (logrotate).",
            "Khởi động lại pipeline Fluentd để tiếp tục thu thập log.",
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
            "Kiểm tra các thay đổi rule firewall gần nhất và khôi phục bản cấu hình trước đó (rollback).",
            "Xác minh kết nối từ app-server đến db-server-01 đã thông suốt.",
        ],
    },
}


def _get_topology_hint(instances: List[str]) -> str:
    """Trích xuất quan hệ kết nối topo mạng cho các thiết bị trong cụm."""
    relations: List[str] = []
    for cat, devices in NETWORK_TOPOLOGY.items():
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
    return "; ".join(relations[:8]) if relations else "Không có thông tin topo bổ sung"


def _aggregate_alerts_for_llm(df) -> List[str]:
    """Tiền xử lý nén cảnh báo trùng lặp và sắp xếp theo thời gian cho LLM."""
    df_sorted = df.sort_values("timestamp")
    grouped: Dict[tuple, Dict[str, Any]] = {}
    for _, row in df_sorted.iterrows():
        key = (row["alert_name"], row["instance"], row["severity"], row["description"])
        if key not in grouped:
            grouped[key] = {
                "first_ts": row["timestamp"],
                "last_ts": row["timestamp"],
                "count": 1,
                "row": row,
            }
        else:
            grouped[key]["last_ts"] = row["timestamp"]
            grouped[key]["count"] += 1

    lines: List[str] = []
    for item in list(grouped.values())[:20]:
        r = item["row"]
        cnt_tag = f" (x{item['count']})" if item["count"] > 1 else ""
        lines.append(
            f"- [{item['first_ts']}]{cnt_tag} ({str(r['severity']).upper()}) "
            f"{r['alert_name']} on {r['instance']}: {r['description']}"
        )
    return lines


def build_training_examples(num_variants_per_scenario: int = 45, seed: int = 42) -> List[Dict[str, Any]]:
    """Sinh tập mẫu instruction-tuning chất lượng cao (đã nén trùng lặp & kèm topology)."""
    examples: List[Dict[str, Any]] = []

    for variant in range(num_variants_per_scenario):
        gen = AlertGenerator(seed=seed + variant * 17, noise_ratio=0.10)
        for s_name in get_all_scenario_names():
            df = gen.generate_single_scenario(s_name, inject_noise=(variant % 2 == 1))
            gold = SCENARIO_GOLD_LABELS.get(s_name, {"priority": "P2", "remediation": ["Kiểm tra thiết bị gốc."]})

            root_rows = df[df["is_root_cause"]]
            if root_rows.empty:
                continue
            root_row = root_rows.iloc[0]
            instances = sorted(df["instance"].unique().tolist())

            alert_lines = _aggregate_alerts_for_llm(df)
            topo_hint = _get_topology_hint(instances)

            user_prompt = (
                "Phân tích cụm cảnh báo mạng sau đây (đã sắp xếp theo thời gian và gộp trùng lặp) "
                "và trả về JSON gồm: root_cause, priority (P1-P4), affected_services, "
                "incident_summary, remediation_steps.\n\n"
                f"Ngữ cảnh Topology liên quan: {topo_hint}\n\n"
                "Danh sách cảnh báo trong cụm:\n" + "\n".join(alert_lines)
            )

            target_json = {
                "root_cause": f"{root_row['instance']}: {root_row['alert_name']} - {root_row['description']}",
                "priority": gold["priority"],
                "affected_services": instances[:5],
                "incident_summary": (
                    f"Sự cố {s_name} bắt nguồn từ {root_row['instance']} ({root_row['alert_name']}), "
                    f"gây lan truyền {len(df) - 1} cảnh báo thứ cấp trên {len(instances)} thiết bị."
                ),
                "remediation_steps": gold["remediation"],
            }

            examples.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT.strip()},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(target_json, ensure_ascii=False)},
                ]
            })

    random.Random(seed).shuffle(examples)
    return examples


def main() -> None:
    examples = build_training_examples(num_variants_per_scenario=45, seed=42)
    split_idx = int(len(examples) * 0.8)
    train_data = examples[:split_idx]
    val_data = examples[split_idx:]

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "finetune_train.jsonl"
    val_path = out_dir / "finetune_val.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[OK] Đã tạo tập dữ liệu Fine-tuning LLM:")
    print(f"  - Train set: {train_path} ({len(train_data)} mẫu)")
    print(f"  - Val set:   {val_path} ({len(val_data)} mẫu)")


if __name__ == "__main__":
    main()
