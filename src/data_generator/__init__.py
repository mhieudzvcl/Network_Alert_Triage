# -*- coding: utf-8 -*-
"""
Data Generator Module - Tạo dữ liệu cảnh báo mạng tổng hợp
Generates realistic synthetic network alerts for testing the AIOps system.
"""

from src.data_generator.fault_scenarios import (
    FaultScenario,
    CascadeAlert,
    FAULT_SCENARIOS,
    get_scenario_by_name,
    get_all_scenario_names,
    NETWORK_TOPOLOGY,
)
from src.data_generator.alert_generator import AlertGenerator

__all__ = [
    "FaultScenario",
    "CascadeAlert",
    "FAULT_SCENARIOS",
    "get_scenario_by_name",
    "get_all_scenario_names",
    "NETWORK_TOPOLOGY",
    "AlertGenerator",
]
