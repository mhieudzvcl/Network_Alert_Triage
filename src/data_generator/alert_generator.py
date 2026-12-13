# -*- coding: utf-8 -*-
"""
Alert Generator - Sinh luồng cảnh báo mạng mô phỏng (Synthetic Alert Stream Generator)
====================================================================================

Tạo ra tập dữ liệu cảnh báo mạng chân thực từ các kịch bản sự cố (Fault Scenarios)
kèm theo nhiễu nền (background noise), nhãn Ground Truth và quan hệ nhân quả.

Generates realistic network alert datasets from fault scenarios, complete with
background noise alerts, Ground Truth labels, and causal relationship tracking.
"""

from __future__ import annotations

import json
import logging
import random
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.data_generator.fault_scenarios import (
    FAULT_SCENARIOS,
    NETWORK_TOPOLOGY,
    CascadeAlert,
    FaultScenario,
    get_all_scenario_names,
    get_scenario_by_name,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Noise Alert Templates - Mẫu cảnh báo nhiễu ngẫu nhiên
# =============================================================================

NOISE_ALERT_TEMPLATES = [
    {
        "alert_name": "HighDiskUsage",
        "severity": "warning",
        "source": "prometheus",
        "description": "Disk space utilization exceeds 82% on mount /var/log",
        "labels": {"mount": "/var/log", "threshold": "80%"},
    },
    {
        "alert_name": "NTPClockSkew",
        "severity": "info",
        "source": "syslog",
        "description": "Clock offset between host and NTP pool exceeds 35ms",
        "labels": {"subsystem": "chrony", "offset": "35ms"},
    },
    {
        "alert_name": "MemoryUsageElevated",
        "severity": "info",
        "source": "cadvisor",
        "description": "Container cache memory utilization elevated above 75%",
        "labels": {"container": "prometheus", "subsystem": "cgroup"},
    },
    {
        "alert_name": "SSHFailedLogin",
        "severity": "warning",
        "source": "syslog",
        "description": "Multiple failed SSH authentication attempts from internal scanner",
        "labels": {"service": "sshd", "port": "22"},
    },
    {
        "alert_name": "CronJobDelayed",
        "severity": "info",
        "source": "prometheus",
        "description": "Routine backup cron job took 18% longer than usual",
        "labels": {"job": "nightly-db-backup"},
    },
    {
        "alert_name": "CertificateRenewalReminder",
        "severity": "info",
        "source": "cert-manager",
        "description": "Internal mTLS service certificate will expire in 28 days",
        "labels": {"issuer": "internal-ca", "cert": "api-internal"},
    },
    {
        "alert_name": "MinorPacketLoss",
        "severity": "warning",
        "source": "snmp_trap",
        "description": "Occasional transient packet drop observed on loopback interface",
        "labels": {"interface": "lo", "drop_rate": "0.1%"},
    },
    {
        "alert_name": "LogRateSpike",
        "severity": "info",
        "source": "syslog",
        "description": "Application debug log volume momentarily spiked by 12%",
        "labels": {"subsystem": "app-logger"},
    },
]


# =============================================================================
# Alert Generator Class
# =============================================================================

class AlertGenerator:
    """
    Bộ sinh cảnh báo mạng tổng hợp (Synthetic Network Alert Generator).

    Hỗ trợ:
    - Sinh cảnh báo từ một hoặc nhiều kịch bản sự cố đã định nghĩa.
    - Chèn cảnh báo nhiễu (noise alerts) theo tỷ lệ cấu hình.
    - Gán nhãn Ground Truth cho từng cảnh báo để phục vụ Evaluation.
    - Xuất dữ liệu sang định dạng pandas DataFrame, CSV, JSON.
    """

    def __init__(
        self,
        seed: Optional[int] = 42,
        noise_ratio: float = 0.15,
        time_jitter_seconds: float = 3.0,
    ) -> None:
        """
        Khởi tạo AlertGenerator.

        Args:
            seed: Seed cho random number generator để tái lập kết quả (reproducibility).
            noise_ratio: Tỷ lệ cảnh báo nhiễu ngẫu nhiên xen lẫn (0.0 đến 0.5).
            time_jitter_seconds: Dao động thời gian ngẫu nhiên thêm vào từng alert.
        """
        self.seed = seed
        self.noise_ratio = max(0.0, min(0.5, noise_ratio))
        self.time_jitter_seconds = time_jitter_seconds

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self._all_instances = self._extract_all_topology_instances()

    def _extract_all_topology_instances(self) -> List[str]:
        """Lấy danh sách tất cả các instance/host trong mạng topology."""
        instances = []
        for category, devices in NETWORK_TOPOLOGY.items():
            if isinstance(devices, dict):
                instances.extend(list(devices.keys()))
        return instances or [
            "core-router-01", "core-router-02", "switch-01", "switch-02",
            "switch-03", "switch-04", "web-server-01", "web-server-02",
            "app-server-01", "app-server-02", "db-server-01", "dns-server-01",
        ]

    def generate_single_scenario(
        self,
        scenario_name: str,
        start_time: Optional[datetime] = None,
        incident_id: Optional[str] = None,
        inject_noise: bool = True,
    ) -> pd.DataFrame:
        """
        Sinh luồng cảnh báo cho một kịch bản sự cố cụ thể.

        Args:
            scenario_name: Tên kịch bản (ví dụ: 'core_router_link_down').
            start_time: Thời điểm bắt đầu sự cố (mặc định: thời điểm hiện tại).
            incident_id: ID tùy chọn cho sự cố (mặc định: tự sinh theo prefix).
            inject_noise: Có chèn cảnh báo nhiễu hay không.

        Returns:
            pd.DataFrame chứa danh sách các cảnh báo đã được sắp xếp theo timestamp.
        """
        scenario = get_scenario_by_name(scenario_name)
        if scenario is None:
            raise ValueError(
                f"Scenario '{scenario_name}' không tồn tại. "
                f"Các kịch bản hợp lệ: {get_all_scenario_names()}"
            )

        if start_time is None:
            start_time = datetime.now(timezone.utc)

        inc_id = incident_id or f"{scenario.incident_id_prefix}_{uuid.uuid4().hex[:6]}"
        alerts: List[Dict[str, Any]] = []

        # 1. Sinh cảnh báo Root Cause (Nguyên nhân gốc)
        root = scenario.root_cause
        root_time = start_time + timedelta(
            seconds=random.uniform(0.0, self.time_jitter_seconds)
        )
        root_alert = {
            "alert_id": f"alert_{uuid.uuid4().hex[:8]}",
            "timestamp": root_time.isoformat(),
            "alert_name": root.alert_name,
            "severity": root.severity,
            "instance": root.instance,
            "source": root.source,
            "description": root.description,
            "labels": json.dumps(root.labels),
            "status": root.status,
            "ground_truth_incident_id": inc_id,
            "is_root_cause": True,
            "is_noise": False,
            "scenario_name": scenario.name,
        }
        alerts.append(root_alert)

        # 2. Sinh các cảnh báo lan truyền (Cascade Alerts)
        for cascade in scenario.cascade_alerts:
            count = max(1, cascade.repeat_count)
            for rep in range(count):
                delay = random.uniform(
                    cascade.delay_seconds_min,
                    max(cascade.delay_seconds_min, cascade.delay_seconds_max)
                ) + (rep * cascade.repeat_interval_sec)
                
                # Thêm jitter
                delay += random.uniform(-self.time_jitter_seconds, self.time_jitter_seconds)
                delay = max(0.1, delay)

                alert_time = start_time + timedelta(seconds=delay)
                c_alert = {
                    "alert_id": f"alert_{uuid.uuid4().hex[:8]}",
                    "timestamp": alert_time.isoformat(),
                    "alert_name": cascade.alert_name,
                    "severity": cascade.severity,
                    "instance": cascade.instance,
                    "source": cascade.source,
                    "description": cascade.description,
                    "labels": json.dumps(cascade.labels),
                    "status": cascade.status,
                    "ground_truth_incident_id": inc_id,
                    "is_root_cause": False,
                    "is_noise": False,
                    "scenario_name": scenario.name,
                }
                alerts.append(c_alert)

        # 3. Chèn cảnh báo nhiễu (Background Noise)
        if inject_noise and self.noise_ratio > 0:
            num_noise = int(len(alerts) * (self.noise_ratio / (1.0 - self.noise_ratio)))
            noise_alerts = self._generate_noise_alerts(
                count=num_noise,
                start_time=start_time,
                duration_minutes=scenario.duration_minutes,
            )
            alerts.extend(noise_alerts)

        df = pd.DataFrame(alerts)
        df["parsed_timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(by="parsed_timestamp").reset_index(drop=True)
        df = df.drop(columns=["parsed_timestamp"])

        logger.info(
            "Scenario '%s' generated %d alerts (incident: %s, noise: %d)",
            scenario.name, len(df), inc_id,
            (df["is_noise"] == True).sum() if "is_noise" in df else 0
        )
        return df

    def _generate_noise_alerts(
        self,
        count: int,
        start_time: datetime,
        duration_minutes: float,
    ) -> List[Dict[str, Any]]:
        """Tạo danh sách các cảnh báo nhiễu ngẫu nhiên không thuộc sự cố nào."""
        noise_alerts: List[Dict[str, Any]] = []
        total_seconds = max(60.0, duration_minutes * 60.0)

        for _ in range(count):
            tpl = random.choice(NOISE_ALERT_TEMPLATES)
            inst = random.choice(self._all_instances)
            offset = random.uniform(0.0, total_seconds)
            alert_time = start_time + timedelta(seconds=offset)

            labels = dict(tpl.get("labels", {}))
            labels["instance"] = inst

            noise_alerts.append({
                "alert_id": f"noise_{uuid.uuid4().hex[:8]}",
                "timestamp": alert_time.isoformat(),
                "alert_name": tpl["alert_name"],
                "severity": tpl["severity"],
                "instance": inst,
                "source": tpl["source"],
                "description": f"[{inst}] {tpl['description']}",
                "labels": json.dumps(labels),
                "status": "firing",
                "ground_truth_incident_id": "noise",
                "is_root_cause": False,
                "is_noise": True,
                "scenario_name": "background_noise",
            })
        return noise_alerts

    def generate_full_benchmark(
        self,
        scenario_names: Optional[List[str]] = None,
        start_time: Optional[datetime] = None,
        inter_incident_delay_minutes: float = 12.0,
        concurrent_pairs: int = 1,
    ) -> pd.DataFrame:
        """
        Sinh tập dữ liệu Benchmark toàn diện gồm nhiều sự cố xảy ra liên tiếp và đồng thời.

        Args:
            scenario_names: Danh sách kịch bản cần chạy (mặc định: tất cả kịch bản).
            start_time: Thời điểm bắt đầu chuỗi kiểm thử.
            inter_incident_delay_minutes: Khoảng cách thời gian trung bình giữa các sự cố.
            concurrent_pairs: Số cặp sự cố được cấu hình xảy ra đồng thời để test độ tách cụm.

        Returns:
            pd.DataFrame tổng hợp toàn bộ các cảnh báo của benchmark.
        """
        names = scenario_names or get_all_scenario_names()
        if start_time is None:
            start_time = datetime.now(timezone.utc) - timedelta(hours=2)

        all_dfs: List[pd.DataFrame] = []
        current_time = start_time

        logger.info(
            "Bắt đầu sinh Benchmark toàn diện với %d kịch bản...",
            len(names)
        )

        for idx, s_name in enumerate(names):
            # Tạo hiệu ứng đồng thời (concurrent) nếu nằm trong danh sách cặp
            if idx > 0 and idx <= concurrent_pairs:
                incident_start = current_time - timedelta(minutes=random.uniform(2.0, 5.0))
            else:
                incident_start = current_time

            df_scenario = self.generate_single_scenario(
                scenario_name=s_name,
                start_time=incident_start,
                inject_noise=True,
            )
            all_dfs.append(df_scenario)

            # Tiến thời gian cho sự cố tiếp theo
            step = timedelta(minutes=random.uniform(
                inter_incident_delay_minutes * 0.7,
                inter_incident_delay_minutes * 1.3
            ))
            current_time += step

        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df["parsed_timestamp"] = pd.to_datetime(combined_df["timestamp"])
        combined_df = combined_df.sort_values(by="parsed_timestamp").reset_index(drop=True)
        combined_df = combined_df.drop(columns=["parsed_timestamp"])

        logger.info(
            "Benchmark hoàn thành: tổng cộng %d cảnh báo từ %d kịch bản.",
            len(combined_df), len(names)
        )
        return combined_df

    @staticmethod
    def save_to_file(df: pd.DataFrame, file_path: Union[str, Path]) -> Path:
        """Lưu DataFrame ra file CSV hoặc JSON."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.suffix.lower() == ".json":
            df.to_json(path, orient="records", indent=2, force_ascii=False)
        else:
            df.to_csv(path, index=False, encoding="utf-8")

        logger.info("Đã lưu %d cảnh báo vào file: %s", len(df), path)
        return path

    @staticmethod
    def load_from_file(file_path: Union[str, Path]) -> pd.DataFrame:
        """Đọc danh sách cảnh báo từ file CSV hoặc JSON."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File không tồn tại: {path}")

        if path.suffix.lower() == ".json":
            df = pd.read_json(path)
        else:
            df = pd.read_csv(path)
        return df


# =============================================================================
# CLI / Standalone execution
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    print("=" * 70)
    print("  AIOps Alert Generator - Test Run")
    print("=" * 70)

    generator = AlertGenerator(seed=42, noise_ratio=0.15)
    scenarios = get_all_scenario_names()
    print(f"Tổng số kịch bản sự cố có sẵn: {len(scenarios)}")
    for i, sc in enumerate(scenarios, 1):
        print(f"  {i}. {sc}")

    print("\nĐang sinh dữ liệu thử nghiệm cho kịch bản: core_router_link_down ...")
    sample_df = generator.generate_single_scenario("core_router_link_down")
    print(f"-> Đã sinh: {len(sample_df)} alerts")
    print(f"-> Root cause alert:\n{sample_df[sample_df['is_root_cause']][['timestamp', 'alert_name', 'instance', 'severity']]}")
    print(f"-> Thống kê mức độ nghiêm trọng:")
    print(sample_df["severity"].value_counts().to_string())

    print("\nSinh dữ liệu Benchmark toàn diện (tất cả kịch bản)...")
    benchmark_df = generator.generate_full_benchmark()
    print(f"-> Tổng số alerts benchmark: {len(benchmark_df)}")
    output_path = Path("results/sample_benchmark_alerts.csv")
    generator.save_to_file(benchmark_df, output_path)
    print(f"-> Đã lưu dữ liệu vào: {output_path}")
    print("Done!")

