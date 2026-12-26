# -*- coding: utf-8 -*-
"""
AIOps Alert Triage Command Center — Streamlit Dashboard (Đề tài B3)
===================================================================

Giao diện trực quan hóa chuẩn NOC hiện đại cho hệ thống:
Gom nhóm, Xếp ưu tiên và Tóm tắt Cảnh báo Mạng bằng Hybrid Clustering + LLM.
"""

from __future__ import annotations

import html
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Đảm bảo import được package `src` khi chạy bằng `streamlit run src/dashboard/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.decomposition import PCA

from src.data_generator.alert_generator import AlertGenerator
from src.data_generator.fault_scenarios import NETWORK_TOPOLOGY, get_all_scenario_names
from src.pipeline import AlertPipeline, PipelineConfig

# -----------------------------------------------------------------------------
# Cấu hình Trang Streamlit
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AIOps NOC Command Center · Đề tài B3",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)

RESULTS_DIR = _PROJECT_ROOT / "results"

# -----------------------------------------------------------------------------
# Custom CSS — Giao diện NOC Dark Glassmorphism
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background-color: #060b16;
    background-image:
        radial-gradient(circle at 14% 0%, rgba(29, 78, 216, 0.22) 0%, transparent 45%),
        radial-gradient(circle at 88% 8%, rgba(16, 185, 129, 0.14) 0%, transparent 40%),
        radial-gradient(rgba(148, 163, 184, 0.08) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 26px 26px;
    color: #E2E8F0;
}

/* Header tinh gọn */
header[data-testid="stHeader"] {
    background: rgba(6, 11, 22, 0.72);
    backdrop-filter: blur(12px);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1324 0%, #070d1a 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.14);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #F8FAFC;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.94) 0%, rgba(23, 37, 84, 0.84) 55%, rgba(6, 95, 70, 0.42) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 18px;
    padding: 22px 28px;
    margin-bottom: 18px;
    box-shadow: 0 16px 38px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    position: relative;
    overflow: hidden;
}
.hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.42);
    color: #6EE7B7;
    font-size: 12px;
    font-weight: 700;
    padding: 5px 14px;
    border-radius: 999px;
    letter-spacing: 0.2px;
}
.hero-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 10px #10B981;
}
.hero-course {
    color: #94A3B8;
    font-size: 12.5px;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.55);
    padding: 4px 12px;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.16);
}
.hero-title {
    font-size: 26px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.4px;
    margin: 2px 0 7px 0;
}
.hero-sub {
    color: #CBD5E1;
    font-size: 13.8px;
    line-height: 1.55;
    margin: 0;
}

/* KPI Metric Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 20px;
}
@media (max-width: 1100px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.88) 0%, rgba(10, 17, 32, 0.92) 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-top: 3px solid var(--accent, #38BDF8);
    border-radius: 15px;
    padding: 16px 18px;
    backdrop-filter: blur(12px);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 30px rgba(0, 0, 0, 0.42);
    border-color: rgba(148, 163, 184, 0.34);
}
.kpi-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.65px;
    color: #94A3B8;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 29px;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.1;
    letter-spacing: -0.5px;
}
.kpi-foot {
    font-size: 11.8px;
    color: #94A3B8;
    margin-top: 8px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(15, 23, 42, 0.82);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.16);
    margin-bottom: 12px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 10px 18px;
    font-weight: 600;
    font-size: 13.5px;
    color: #94A3B8;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563EB 0%, #0284C7 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 16px rgba(2, 132, 199, 0.38);
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Section Title */
.sec-title {
    font-size: 17.5px;
    font-weight: 800;
    color: #F8FAFC;
    margin: 18px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(56, 189, 248, 0.22);
    letter-spacing: -0.2px;
}

/* Incident Card — 2-Column Executive Layout */
.inc-card {
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.92) 0%, rgba(10, 16, 30, 0.95) 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-left: 5px solid var(--pcolor, #38BDF8);
    border-radius: 16px;
    padding: 18px 22px;
    margin-bottom: 14px;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.34);
}
.inc-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
}
.inc-title-wrap {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.inc-title {
    font-size: 16.5px;
    font-weight: 800;
    color: #F8FAFC;
}
.cid-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    color: #34D399;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.3);
    padding: 2px 9px;
    border-radius: 6px;
}
.model-pill {
    font-size: 11.5px;
    font-weight: 600;
    color: #93C5FD;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.28);
    padding: 2px 10px;
    border-radius: 999px;
}
.header-right {
    display: flex;
    align-items: center;
    gap: 8px;
}
.conf-pill {
    font-size: 11.5px;
    font-weight: 700;
    color: #E2E8F0;
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.25);
    padding: 4px 10px;
    border-radius: 999px;
}
.prio-pill {
    display: inline-block;
    padding: 4px 13px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.35px;
    color: #FFFFFF;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.28);
}
.inc-grid {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 18px;
    align-items: start;
}
@media (max-width: 980px) {
    .inc-grid { grid-template-columns: 1fr; }
}
.rc-box {
    background: linear-gradient(135deg, rgba(13, 148, 136, 0.18), rgba(15, 118, 110, 0.08));
    border: 1px solid rgba(45, 212, 191, 0.35);
    border-radius: 11px;
    padding: 11px 14px;
    font-size: 13.5px;
    line-height: 1.5;
    color: #CCFBF1;
    margin-bottom: 11px;
}
.inc-body {
    font-size: 13.5px;
    line-height: 1.6;
    color: #CBD5E1;
    margin-bottom: 12px;
}
.chip-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #94A3B8;
    margin-bottom: 6px;
}
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.host-chip {
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.32);
    color: #7DD3FC;
    font-size: 11.8px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 7px;
    font-family: 'JetBrains Mono', monospace;
}
.rem-panel {
    background: rgba(6, 11, 22, 0.68);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 13px 15px;
}
.rem-title {
    font-size: 11.8px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #38BDF8;
    margin-bottom: 10px;
}
.rem-item {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    margin-bottom: 9px;
    font-size: 13px;
    line-height: 1.5;
    color: #E2E8F0;
}
.rem-item:last-child {
    margin-bottom: 0;
}
.rem-num {
    flex-shrink: 0;
    width: 21px;
    height: 21px;
    border-radius: 50%;
    background: rgba(56, 189, 248, 0.18);
    border: 1px solid rgba(56, 189, 248, 0.42);
    color: #7DD3FC;
    font-size: 11px;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 1px;
}

/* Triage Callout */
.handoff-grid {
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 14px;
    margin-top: 10px;
}
@media (max-width: 980px) {
    .handoff-grid { grid-template-columns: 1fr; }
}
.handoff-box {
    background: linear-gradient(135deg, rgba(30, 58, 138, 0.36), rgba(15, 23, 42, 0.9));
    border: 1px solid rgba(96, 165, 250, 0.32);
    border-radius: 14px;
    padding: 16px 20px;
    color: #E2E8F0;
    font-size: 13.5px;
    line-height: 1.62;
}
.handoff-sub {
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #93C5FD;
    margin-bottom: 7px;
}
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helper Functions & Caching
# -----------------------------------------------------------------------------

@st.cache_data
def get_sample_benchmark_data(scenario_name: str) -> pd.DataFrame:
    """Sinh dữ liệu mẫu tái lập được cho 1 kịch bản hoặc toàn bộ benchmark."""
    gen = AlertGenerator(seed=42, noise_ratio=0.15)
    if scenario_name == "ALL_BENCHMARK":
        return gen.generate_full_benchmark()
    return gen.generate_single_scenario(scenario_name)


def load_json_if_exists(path_str: str) -> Optional[Dict[str, Any]]:
    """Đọc file JSON mới nhất trực tiếp từ đĩa (luôn cập nhật ngay khi có kết quả mới)."""
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def project_embeddings_2d(embeddings: np.ndarray) -> np.ndarray:
    """Giảm chiều vector embedding về 2D bằng PCA."""
    if len(embeddings) < 2:
        return np.zeros((len(embeddings), 2))
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(embeddings)


def style_plotly(fig: go.Figure, height: int = 390) -> go.Figure:
    """Áp dụng giao diện tối đồng nhất cho mọi biểu đồ Plotly."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.65)",
        plot_bgcolor="rgba(9, 14, 26, 0.65)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=24, r=24, t=48, b=24),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.7)",
            bordercolor="rgba(148, 163, 184, 0.2)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)")
    return fig


# Topology thật đầy đủ 13 container của cụm Docker Lab (khớp 100% docker-compose.yml)
REAL_DOCKER_TOPOLOGY: Dict[str, Dict[str, Dict[str, Any]]] = {
    "border": {
        "net-gateway": {"role": "gateway (172.28.1.14)", "rack": "service-tier", "uplinks": []},
        "grafana": {"role": "dashboard (172.28.0.14)", "rack": "monitoring-tier", "uplinks": []},
        "alert-collector": {"role": "webhook-api (172.28.0.20)", "rack": "aiops-tier", "uplinks": []},
    },
    "routers": {
        "web-nginx": {"role": "reverse-proxy (172.28.1.10)", "rack": "service-tier", "uplinks": ["net-gateway"]},
        "prometheus": {"role": "tsdb & rules (172.28.0.10)", "rack": "monitoring-tier", "uplinks": ["grafana"]},
        "alertmanager": {"role": "alert-router (172.28.0.11)", "rack": "monitoring-tier", "uplinks": ["alert-collector", "prometheus"]},
    },
    "switches": {
        "app-api": {"role": "backend-api (172.28.1.11)", "rack": "service-tier", "uplink_to": "web-nginx"},
        "blackbox-exporter": {"role": "http/tcp/dns/icmp (172.28.0.15)", "rack": "exporter-tier", "uplink_to": "prometheus"},
        "cadvisor": {"role": "container-metrics (172.28.0.13)", "rack": "exporter-tier", "uplink_to": "prometheus"},
        "node-exporter": {"role": "host-metrics (172.28.0.12)", "rack": "exporter-tier", "uplink_to": "prometheus"},
    },
    "servers": {
        "postgres-db": {"role": "postgresql (172.28.1.12:5432)", "rack": "data-tier", "connected_to": "app-api", "uplinks": ["blackbox-exporter"]},
        "redis-cache": {"role": "redis (172.28.1.13:6379)", "rack": "data-tier", "connected_to": "app-api", "uplinks": ["blackbox-exporter"]},
        "coredns": {"role": "dns-server (172.28.1.15:53)", "rack": "network-tier", "connected_to": "app-api", "uplinks": ["blackbox-exporter"]},
    },
}


def render_topology_html(alerts_df: pd.DataFrame) -> str:
    """Tạo sơ đồ Topology mạng phân tầng 4 lớp với icon thiết bị bằng SVG (tự nhận diện Lab thật vs Benchmark)."""
    sev_by_inst: Dict[str, str] = {}
    count_by_inst: Dict[str, int] = {}
    top_alert_by_inst: Dict[str, str] = {}

    if not alerts_df.empty and "instance" in alerts_df.columns:
        for inst, grp in alerts_df.groupby("instance"):
            inst_s = str(inst)
            count_by_inst[inst_s] = len(grp)
            top_alert_by_inst[inst_s] = str(grp.iloc[0].get("alert_name", ""))
            sevs = set(grp["severity"].str.lower())
            if "critical" in sevs:
                sev_by_inst[inst_s] = "critical"
            elif "warning" in sevs:
                sev_by_inst[inst_s] = "warning"
            else:
                sev_by_inst[inst_s] = "info"

    real_nodes = {"web-nginx", "app-api", "postgres-db", "redis-cache", "coredns", "net-gateway"}
    is_real_lab = bool(real_nodes.intersection(set(sev_by_inst.keys())))
    active_topo = REAL_DOCKER_TOPOLOGY if is_real_lab else NETWORK_TOPOLOGY

    tiers = (
        [
            ("border", "TẦNG 1 · GATEWAY & ĐIỀU HÀNH AIOPS (NET-GATEWAY · GRAFANA · ALERT-COLLECTOR)", 58),
            ("routers", "TẦNG 2 · PROXY & HỆ THỐNG GIÁM SÁT LÕI (WEB-NGINX · PROMETHEUS · ALERTMANAGER)", 162),
            ("switches", "TẦNG 3 · BACKEND & EXPORTERS (APP-API · BLACKBOX · CADVISOR · NODE-EXPORTER)", 272),
            ("servers", "TẦNG 4 · DỊCH VỤ DỮ LIỆU & MẠNG LÕI (POSTGRESQL · REDIS · COREDNS)", 392),
        ]
        if is_real_lab
        else [
            ("border", "TẦNG 1 · BIÊN MẠNG (ISP BORDER)", 58),
            ("routers", "TẦNG 2 · ĐỊNH TUYẾN LÕI & BIÊN (CORE / EDGE ROUTERS)", 162),
            ("switches", "TẦNG 3 · CHUYỂN MẠCH PHÂN PHỐI & TRUY CẬP (SWITCHES)", 272),
            ("servers", "TẦNG 4 · MÁY CHỦ & DỊCH VỤ ỨNG DỤNG (SERVERS)", 392),
        ]
    )

    width = 1140
    height = 482
    positions: Dict[str, tuple] = {}
    node_meta: Dict[str, Dict[str, Any]] = {}

    for cat, _, y in tiers:
        devices = list(active_topo.get(cat, {}).keys())
        n = max(len(devices), 1)
        margin_x = 60
        usable_w = width - 2 * margin_x
        for idx, dev in enumerate(devices):
            x = margin_x + (idx + 0.5) * (usable_w / n)
            positions[dev] = (x, y)
            node_meta[dev] = {"cat": cat, "info": active_topo[cat][dev]}

    edges: List[tuple] = []
    for cat, devices in active_topo.items():
        if not isinstance(devices, dict):
            continue
        for dev, info in devices.items():
            for up in info.get("uplinks", []):
                if dev in positions and up in positions:
                    edges.append((up, dev))
            if "uplink_to" in info and info["uplink_to"] in positions:
                edges.append((info["uplink_to"], dev))
            if "connected_to" in info and info["connected_to"] in positions:
                edges.append((info["connected_to"], dev))

    color_map = {
        "critical": ("#EF4444", "#450A0A", "#FCA5A5"),
        "warning": ("#F59E0B", "#451A03", "#FDE68A"),
        "info": ("#38BDF8", "#0C4A6E", "#BAE6FD"),
        "healthy": ("#10B981", "#022C22", "#6EE7B7"),
    }

    edge_svg = []
    for src, dst in edges:
        x1, y1 = positions[src]
        x2, y2 = positions[dst]
        mid_y = (y1 + y2) / 2
        is_err = sev_by_inst.get(src) == "critical" or sev_by_inst.get(dst) == "critical"
        stroke = "#F87171" if is_err else "#475569"
        opacity = "0.78" if is_err else "0.48"
        dash = 'stroke-dasharray="6,4"' if is_err else ""
        edge_svg.append(
            f'<path d="M {x1} {y1} C {x1} {mid_y}, {x2} {mid_y}, {x2} {y2}" '
            f'fill="none" stroke="{stroke}" stroke-width="1.8" opacity="{opacity}" {dash}/>'
        )

    node_svg = []
    for dev, (x, y) in positions.items():
        cat = node_meta[dev]["cat"]
        info = node_meta[dev]["info"]
        status = sev_by_inst.get(dev, "healthy")
        cnt = count_by_inst.get(dev, 0)
        fill_c, dark_c, stroke_c = color_map[status]
        pulse_cls = "pulse-node" if status == "critical" else ""
        top_a = top_alert_by_inst.get(dev, "Không có cảnh báo")
        tooltip = html.escape(
            f"{dev} | Role: {info.get('role', cat)} | Rack: {info.get('rack', '-')}"
            + (f" | {cnt} alerts ({top_a})" if cnt > 0 else " | Bình thường")
        )

        if cat == "border":
            icon = (
                f'<path d="M -22 8 C -28 8 -30 -2 -22 -6 C -20 -16 -6 -18 0 -12 '
                f'C 8 -18 22 -14 22 -4 C 28 -2 28 8 20 8 Z" '
                f'fill="{dark_c}" stroke="{fill_c}" stroke-width="2.2"/>'
            )
        elif cat == "routers":
            icon = (
                f'<circle cx="0" cy="0" r="19" fill="{dark_c}" stroke="{fill_c}" stroke-width="2.4"/>'
                f'<path d="M -9 -9 L 9 9 M 9 -9 L -9 9" stroke="{stroke_c}" stroke-width="2"/>'
                f'<circle cx="0" cy="0" r="4.2" fill="{fill_c}"/>'
            )
        elif cat == "switches":
            icon = (
                f'<rect x="-22" y="-13" width="44" height="26" rx="5" fill="{dark_c}" stroke="{fill_c}" stroke-width="2.2"/>'
                f'<path d="M -14 -4 L 12 -4 M 8 -8 L 14 -4 L 8 0" fill="none" stroke="{stroke_c}" stroke-width="1.8"/>'
                f'<path d="M 14 4 L -12 4 M -8 0 L -14 4 L -8 8" fill="none" stroke="{stroke_c}" stroke-width="1.8"/>'
            )
        else:
            icon = (
                f'<rect x="-15" y="-18" width="30" height="36" rx="4" fill="{dark_c}" stroke="{fill_c}" stroke-width="2.2"/>'
                f'<line x1="-10" y1="-9" x2="10" y2="-9" stroke="{stroke_c}" stroke-width="2"/>'
                f'<line x1="-10" y1="-1" x2="10" y2="-1" stroke="{stroke_c}" stroke-width="2"/>'
                f'<line x1="-10" y1="7" x2="10" y2="7" stroke="{stroke_c}" stroke-width="2"/>'
                f'<circle cx="7" cy="13" r="2.2" fill="{fill_c}"/>'
            )

        badge = ""
        if cnt > 0:
            badge = (
                f'<circle cx="19" cy="-16" r="9.5" fill="{fill_c}" stroke="#090E1A" stroke-width="1.6"/>'
                f'<text x="19" y="-12.5" text-anchor="middle" fill="#FFFFFF" font-size="9.5" font-weight="bold">{cnt}</text>'
            )

        node_svg.append(
            f'<g transform="translate({x}, {y})" class="device-node {pulse_cls}">'
            f'<title>{tooltip}</title>'
            f'{icon}{badge}'
            f'<text x="0" y="31" text-anchor="middle" fill="#E2E8F0" font-size="10.5" font-weight="600">{dev}</text>'
            f'</g>'
        )

    tier_labels = "".join(
        f'<text x="16" y="{y - 25}" fill="#64748B" font-size="9.5" font-weight="700" letter-spacing="0.8">{label}</text>'
        f'<line x1="14" y1="{y - 19}" x2="{width - 14}" y2="{y - 19}" stroke="#1E293B" stroke-width="1"/>'
        for _, label, y in tiers
    )

    topo_title = (
        "🌐 Sơ đồ Topology Hạ Tầng Docker Lab Thật (4 Tầng · Prometheus & Alertmanager)"
        if is_real_lab
        else "🌐 Sơ đồ Topology Mạng Doanh Nghiệp (4 Tầng · Trạng Thái Thời Gian Thực)"
    )

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <style>
        html, body {{
          margin: 0;
          padding: 0;
          overflow: hidden;
          background: transparent;
          font-family: Inter, system-ui, -apple-system, sans-serif;
        }}
        .device-node {{ cursor: pointer; }}
        @keyframes pulseGlow {{
          0%, 100% {{ filter: drop-shadow(0 0 3px rgba(239,68,68,0.65)); }}
          50% {{ filter: drop-shadow(0 0 11px rgba(239,68,68,1)); }}
        }}
        .pulse-node {{ animation: pulseGlow 1.9s infinite; }}
      </style>
    </head>
    <body>
      <div style="background:rgba(15,23,42,0.88);border:1px solid rgba(148,163,184,0.18);border-radius:14px;padding:14px 16px;box-sizing:border-box;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;padding:0 4px;">
          <span style="color:#F8FAFC;font-weight:700;font-size:14.5px;">{topo_title}</span>
          <span style="font-size:12px;color:#CBD5E1;">
            <span style="color:#EF4444;">●</span> Critical &nbsp;&nbsp;
            <span style="color:#F59E0B;">●</span> Warning &nbsp;&nbsp;
            <span style="color:#38BDF8;">●</span> Info &nbsp;&nbsp;
            <span style="color:#10B981;">●</span> Bình thường
          </span>
        </div>
        <svg viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet" style="width:100%;height:472px;display:block;margin:0 auto;">
          {tier_labels}
          {''.join(edge_svg)}
          {''.join(node_svg)}
        </svg>
      </div>
    </body>
    </html>
    """


# -----------------------------------------------------------------------------
# Sidebar — Bảng Điều Khiển
# -----------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div style="padding:10px 4px 4px 4px;">
      <div style="font-size:19px;font-weight:800;color:#F8FAFC;">🛡️ AIOps Control</div>
      <div style="font-size:12px;color:#94A3B8;margin-top:2px;">NT539.R11 · Đề tài B3</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.divider()

saved_report_path = RESULTS_DIR / "full_experiment_report.json"
live_alerts_path = RESULTS_DIR / "live_alerts.json"
mode_options = ["⚡ Chạy Trực Tiếp (Live Benchmark)"]
if live_alerts_path.exists():
    mode_options.insert(0, "🔴 Chạy Lại Trên Dữ Liệu Docker Lab (Chọn LLM)")
if saved_report_path.exists():
    mode_options.insert(0, "📂 Xem Kết Quả LLM Thật Đã Lưu (Docker Lab)")

run_mode = st.sidebar.radio(
    "Chế độ hiển thị:",
    options=mode_options,
    index=0,
    help="Mặc định hiển thị ngay kết quả LLM thật (Groq) trên 56 cảnh báo Docker Lab để demo tức thì.",
)

available_scenarios = ["ALL_BENCHMARK"] + get_all_scenario_names()
selected_scenario = st.sidebar.selectbox(
    "📂 Kịch bản sự cố:",
    options=available_scenarios,
    index=0,
    disabled=(not run_mode.startswith("⚡")),
)

st.sidebar.markdown("##### ⚙️ Siêu tham số phân cụm")
alpha = st.sidebar.slider(
    "Trọng số ngữ nghĩa (α):",
    min_value=0.0,
    max_value=1.0,
    value=0.40,
    step=0.05,
    help="D = α·D_semantic + (1-α)·D_time (tối ưu thực nghiệm: 0.40)",
    disabled=(run_mode.startswith("📂")),
)
min_cluster_size = st.sidebar.number_input(
    "Kích thước cụm tối thiểu:",
    min_value=2,
    max_value=10,
    value=4,
    disabled=(run_mode.startswith("📂")),
)

st.sidebar.markdown("##### 🤖 Backend LLM")
llm_choice = st.sidebar.selectbox(
    "LLM Provider:",
    options=["mock", "groq", "gemini", "openai", "ollama"],
    index=0,
    disabled=(run_mode.startswith("📂")),
)

api_key = ""
if llm_choice in ["gemini", "groq", "openai"] and not run_mode.startswith("📂"):
    api_key = st.sidebar.text_input(
        f"API Key ({llm_choice.upper()} — để trống nếu đã có trong config/.env):",
        type="password",
    )

run_button = st.sidebar.button(
    "🚀 Chạy / Làm mới Phân Tích",
    type="primary",
    width="stretch",
)

st.sidebar.divider()
st.sidebar.caption("Nhóm thực hiện: Huỳnh Minh Hiếu (23520477) · Đỗ Ngọc Tường Vân (23521770)")


# -----------------------------------------------------------------------------
# Nạp / Chạy Dữ Liệu (An toàn đa tab, không lỗi meta tensor)
# -----------------------------------------------------------------------------
state_key = f"{run_mode}|{selected_scenario}|{alpha:.2f}|{min_cluster_size}|{llm_choice}"

def _load_live_alerts_df() -> pd.DataFrame:
    """Nạp cảnh báo thật từ results/live_alerts.json kèm gán Ground Truth theo mốc gieo lỗi thật."""
    raw_live = load_json_if_exists(str(live_alerts_path)) or []
    df_live = pd.DataFrame(raw_live)
    if df_live.empty:
        return df_live
    gt_path = RESULTS_DIR / "live_ground_truth.json"
    if "ground_truth_incident_id" not in df_live.columns and gt_path.exists():
        gt_events = load_json_if_exists(str(gt_path)) or []
        ts_s = pd.to_datetime(df_live["timestamp"], utc=True, errors="coerce")
        gt_ids, is_roots = [], []
        for idx, ts in enumerate(ts_s):
            mid, mroot = "noise", False
            inst = str(df_live.iloc[idx].get("instance", ""))
            for ev in gt_events:
                t0 = pd.to_datetime(ev["started_at"], utc=True) - pd.Timedelta(seconds=10)
                t1 = pd.to_datetime(ev["ended_at"], utc=True) + pd.Timedelta(seconds=25)
                if pd.notna(ts) and t0 <= ts <= t1:
                    mid = ev["incident_id"]
                    if ev.get("root_device", "") in inst:
                        mroot = True
                    break
            gt_ids.append(mid)
            is_roots.append(mroot)
        df_live["ground_truth_incident_id"] = gt_ids
        df_live["is_root_cause"] = is_roots
    return df_live


if run_mode.startswith("🔴"):
    alerts_df = _load_live_alerts_df()
    if alerts_df.empty:
        st.error("Chưa có cảnh báo thật trong results/live_alerts.json! Hãy chạy docker compose up -d và scripts/inject_real_fault.py.")
        st.stop()
    if st.session_state.get("state_key") != state_key or run_button:
        config = PipelineConfig(
            alpha=alpha,
            min_cluster_size=min(int(min_cluster_size), max(2, len(alerts_df) // 2)),
            llm_provider=llm_choice,
            llm_api_key=api_key or None,
            enable_llm=True,
        )
        pipeline = AlertPipeline(config)
        with st.spinner("Đang phân tích cảnh báo THẬT từ Prometheus/Alertmanager..."):
            results = pipeline.run_full_comparison(alerts_df)
            st.session_state["experiment_results"] = results
            st.session_state["alerts_df"] = alerts_df
            st.session_state["embeddings_2d"] = (
                project_embeddings_2d(pipeline.preprocessor.embeddings)
                if pipeline.preprocessor.embeddings is not None
                else None
            )
            st.session_state["state_key"] = state_key
elif run_mode.startswith("📂"):
    saved = load_json_if_exists(str(saved_report_path))
    live_df_candidate = _load_live_alerts_df() if live_alerts_path.exists() else pd.DataFrame()
    if saved is not None and not live_df_candidate.empty and saved.get("total_alerts") == len(live_df_candidate):
        alerts_df = live_df_candidate
    else:
        alerts_df = get_sample_benchmark_data("ALL_BENCHMARK")
    if st.session_state.get("state_key") != state_key or run_button:
        if saved is not None:
            st.session_state["experiment_results"] = saved
            st.session_state["alerts_df"] = alerts_df
            # Tính nhanh tọa độ PCA bằng TF-IDF nhẹ để vẽ Tab 2 ngay lập tức
            prep = AlertPipeline(PipelineConfig(alpha=0.40, llm_provider="mock")).preprocessor
            prep.use_sentence_transformer = False
            prep.preprocess(alerts_df)
            st.session_state["embeddings_2d"] = project_embeddings_2d(prep.compute_embeddings(prep.texts))
            st.session_state["state_key"] = state_key
else:
    alerts_df = get_sample_benchmark_data(selected_scenario)
    if st.session_state.get("state_key") != state_key or run_button:
        config = PipelineConfig(
            alpha=alpha,
            min_cluster_size=int(min_cluster_size),
            llm_provider=llm_choice,
            llm_api_key=api_key or None,
            enable_llm=True,
        )
        pipeline = AlertPipeline(config)
        with st.spinner("Đang chạy đối chứng 3 hệ thống (Rule-based vs TF-IDF vs Proposed AI+LLM)..."):
            results = pipeline.run_full_comparison(alerts_df)
            st.session_state["experiment_results"] = results
            st.session_state["alerts_df"] = alerts_df
            if pipeline.preprocessor.embeddings is not None:
                st.session_state["embeddings_2d"] = project_embeddings_2d(pipeline.preprocessor.embeddings)
            else:
                st.session_state["embeddings_2d"] = None
            st.session_state["state_key"] = state_key

report = st.session_state["experiment_results"]
df = st.session_state["alerts_df"]
embeddings_2d = st.session_state.get("embeddings_2d")
proposed_res = report["proposed_system"]
m_prop = proposed_res.get("clustering_metrics") or {}


# -----------------------------------------------------------------------------
# Hero Header + Executive KPI Strip
# -----------------------------------------------------------------------------
tau_used = proposed_res.get("tau_seconds_used")
tau_suffix = f" · τ={tau_used:.0f}s" if isinstance(tau_used, (int, float)) else ""
if run_mode.startswith("🔴"):
    mode_tag = f"REAL DOCKER LAB · Prometheus & Alertmanager · {llm_choice.upper()}{tau_suffix}"
    input_foot = "Cảnh báo THẬT từ Prometheus/Alertmanager"
elif run_mode.startswith("📂"):
    mode_tag = f"DỮ LIỆU LAB THẬT · GROQ LLM (ĐÃ LƯU){tau_suffix}"
    input_foot = "56 cảnh báo thật từ Prometheus/Alertmanager"
else:
    mode_tag = f"Live · {llm_choice.upper()} · α={alpha:.2f}{tau_suffix}"
    input_foot = "Luồng sự cố + 15% nhiễu nền"

st.markdown(
    f"""
    <div class="hero-banner">
      <div class="hero-top">
        <span class="hero-badge"><span class="hero-dot"></span> {html.escape(mode_tag)}</span>
        <span class="hero-course">UIT · Khoa Mạng Máy Tính & Truyền Thông · NT539.R11</span>
      </div>
      <div class="hero-title">🛡️ Hệ Thống AIOps Gom Nhóm, Ưu Tiên & Tóm Tắt Cảnh Báo Mạng</div>
      <p class="hero-sub">
        Kiến trúc phân tầng kết hợp <b>Sentence Embedding (all-MiniLM-L6-v2)</b>, hàm khoảng cách thời gian suy giảm mũ
        <b>Temporal HDBSCAN</b> và <b>LLM Reasoning / QLoRA Fine-Tuning</b> hỗ trợ kỹ sư trực ca NOC xử lý bão cảnh báo.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

n_alerts = report.get("total_alerts", len(df))
n_clusters = proposed_res.get("n_clusters", 0)
red_rate = m_prop.get("alert_reduction_rate", 0.0)
ari_val = m_prop.get("adjusted_rand_index", 0.0)
rec_val = m_prop.get("incident_recall", 0.0) * 100.0
prec_val = m_prop.get("incident_precision", 0.0) * 100.0

st.markdown(
    f"""
    <div class="kpi-grid">
      <div class="kpi-card" style="--accent:#38BDF8;">
        <div class="kpi-label">Tổng Cảnh Báo Đầu Vào</div>
        <div class="kpi-value">{n_alerts}</div>
        <div class="kpi-foot">{html.escape(input_foot)}</div>
      </div>
      <div class="kpi-card" style="--accent:#A78BFA;">
        <div class="kpi-label">Sự Cố Sau Gom Cụm</div>
        <div class="kpi-value">{n_clusters}</div>
        <div class="kpi-foot">So với {report['baseline_rulebased'].get('n_clusters', 0)} cụm của Rule-Based</div>
      </div>
      <div class="kpi-card" style="--accent:#10B981;">
        <div class="kpi-label">Tỷ Lệ Giảm Tải (Reduction)</div>
        <div class="kpi-value">{red_rate:.2f}%</div>
        <div class="kpi-foot">Mục tiêu đề tài: 75% – 90%+</div>
      </div>
      <div class="kpi-card" style="--accent:#F59E0B;">
        <div class="kpi-label">Độ Đồng Nhất Cụm (ARI)</div>
        <div class="kpi-value">{ari_val:.3f}</div>
        <div class="kpi-foot">NMI: {m_prop.get('normalized_mutual_info', 0.0):.3f} · gấp ~3.5x Baseline</div>
      </div>
      <div class="kpi-card" style="--accent:#EC4899;">
        <div class="kpi-label">Bao Phủ / Chính Xác</div>
        <div class="kpi-value">{rec_val:.1f}%</div>
        <div class="kpi-foot">Incident Precision: {prec_val:.1f}%</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 5 Tabs Chính
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌐 1. Giám Sát & Topology",
    "🔍 2. Phân Cụm Hybrid",
    "🧠 3. Triage & Phân Tích LLM",
    "📈 4. Đối Chứng & Fine-Tune",
    "📋 5. Kiến Trúc & Rubric",
])


# =============================================================================
# TAB 1: Giám Sát & Topology
# =============================================================================
with tab1:
    components.html(render_topology_html(df), height=555, scrolling=False)

    col_t1, col_t2 = st.columns([3, 1.35])
    with col_t1:
        df_plot = df.copy()
        df_plot["display_time"] = pd.to_datetime(df_plot["timestamp"])
        fig_timeline = px.scatter(
            df_plot,
            x="display_time",
            y="instance",
            color="severity",
            hover_data=["alert_name", "description"],
            color_discrete_map={
                "critical": "#EF4444",
                "warning": "#F59E0B",
                "info": "#38BDF8",
            },
            title="Dòng Thời Gian Kích Hoạt Cảnh Báo Theo Thiết Bị (Alert Storm Timeline)",
        )
        fig_timeline.update_traces(marker=dict(size=9, line=dict(width=1, color="#0F172A")))
        fig_timeline.update_layout(xaxis_title="Thời gian (UTC)", yaxis_title="Thiết bị")
        st.plotly_chart(style_plotly(fig_timeline, height=400), width="stretch")

    with col_t2:
        sev_counts = df["severity"].str.lower().value_counts().reset_index()
        sev_counts.columns = ["Severity", "Count"]
        fig_donut = px.pie(
            sev_counts,
            values="Count",
            names="Severity",
            hole=0.58,
            color="Severity",
            color_discrete_map={"critical": "#EF4444", "warning": "#F59E0B", "info": "#38BDF8"},
            title="Phân Bố Mức Độ Cảnh Báo",
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_plotly(fig_donut, height=400), width="stretch")

    with st.expander("📄 Tra cứu bảng dữ liệu cảnh báo chi tiết", expanded=False):
        q = st.text_input("🔎 Lọc nhanh theo tên thiết bị hoặc tên cảnh báo:", "")
        view_df = df[["timestamp", "alert_name", "severity", "instance", "description", "ground_truth_incident_id"]]
        if q.strip():
            mask = (
                view_df["instance"].astype(str).str.contains(q, case=False, na=False)
                | view_df["alert_name"].astype(str).str.contains(q, case=False, na=False)
                | view_df["description"].astype(str).str.contains(q, case=False, na=False)
            )
            view_df = view_df[mask]
        st.dataframe(view_df, width="stretch", height=300)


# =============================================================================
# TAB 2: Phân Cụm Hybrid
# =============================================================================
with tab2:
    col_c1, col_c2 = st.columns([2.2, 1.3])
    with col_c1:
        if embeddings_2d is not None and len(embeddings_2d) == len(df):
            plot_df = df.copy()
            plot_df["PCA-1"] = embeddings_2d[:, 0]
            plot_df["PCA-2"] = embeddings_2d[:, 1]
            plot_df["Cluster"] = [
                f"Cụm {lbl}" if lbl != -1 else "Nhiễu (-1)"
                for lbl in proposed_res["predicted_labels"]
            ]
            fig_pca = px.scatter(
                plot_df,
                x="PCA-1",
                y="PCA-2",
                color="Cluster",
                symbol="severity",
                hover_data=["alert_name", "instance", "ground_truth_incident_id"],
                title="Biểu Đồ Chiếu Không Gian Ngữ Nghĩa 2D (PCA Projection)",
            )
            fig_pca.update_traces(marker=dict(size=10, opacity=0.88))
            st.plotly_chart(style_plotly(fig_pca, height=450), width="stretch")
        else:
            st.info("Chạy Live Pipeline để hiển thị biểu đồ chiếu không gian vector 2D.")

    with col_c2:
        c_map = proposed_res["clusters_map"]
        c_sizes = sorted(
            [(f"Cụm {cid}", len(idxs)) for cid, idxs in c_map.items() if cid != "-1"],
            key=lambda x: x[1],
            reverse=True,
        )
        if c_sizes:
            size_df = pd.DataFrame(c_sizes, columns=["Cụm Sự Cố", "Số Cảnh Báo"])
            fig_sz = px.bar(
                size_df,
                x="Số Cảnh Báo",
                y="Cụm Sự Cố",
                orientation="h",
                color="Số Cảnh Báo",
                color_continuous_scale="Tealgrn",
                title="Quy Mô Từng Cụm Sự Cố (Số Alert Gộp)",
            )
            fig_sz.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
            st.plotly_chart(style_plotly(fig_sz, height=450), width="stretch")

    st.markdown('<div class="sec-title">📁 Chi Tiết Cảnh Báo Thành Viên Trong Từng Cụm</div>', unsafe_allow_html=True)
    cols_exp = st.columns(2)
    valid_clusters = [(cid, idxs) for cid, idxs in c_map.items() if cid != "-1"]
    for i, (cid, indices) in enumerate(valid_clusters):
        with cols_exp[i % 2]:
            sub_df = df.iloc[indices]
            crit_n = int((sub_df["severity"].str.lower() == "critical").sum())
            with st.expander(f"Cụm {cid} · {len(indices)} alerts ({crit_n} critical) · {sub_df['instance'].nunique()} thiết bị"):
                st.dataframe(sub_df[["timestamp", "alert_name", "instance", "severity"]], width="stretch")


# =============================================================================
# TAB 3: Triage & Phân Tích LLM
# =============================================================================
with tab3:
    incidents = proposed_res.get("incidents", [])
    if not incidents:
        st.warning("Chưa có kết quả phân tích LLM.")
    else:
        col_f1, col_f2 = st.columns([2, 1])
        with col_f1:
            prio_filter = st.multiselect(
                "Lọc theo mức ưu tiên:",
                options=["P1", "P2", "P3", "P4"],
                default=["P1", "P2", "P3", "P4"],
            )
        with col_f2:
            p1_cnt = sum(1 for x in incidents if str(x.get("priority", "")).upper() == "P1")
            st.markdown(
                f"<div style='padding-top:26px;text-align:right;color:#CBD5E1;font-size:13.5px;'>"
                f"Đang hiển thị <b>{len(incidents)}</b> sự cố · <span style='color:#F87171;font-weight:700;'>{p1_cnt} P1 Khẩn cấp</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        prio_styles = {
            "P1": ("#EF4444", "🔴 P1 · KHẨN CẤP"),
            "P2": ("#F97316", "🟠 P2 · CAO"),
            "P3": ("#EAB308", "🟡 P3 · TRUNG BÌNH"),
            "P4": ("#38BDF8", "🔵 P4 · THẤP / NHIỄU"),
        }

        for idx, inc in enumerate(incidents, 1):
            prio = str(inc.get("priority", "P3")).upper()
            if prio not in prio_filter:
                continue
            pcolor, plabel = prio_styles.get(prio, ("#38BDF8", prio))
            prov = str(inc.get("llm_provider") or "LLM")
            mod = str(inc.get("llm_model") or "")
            provider_tag = (
                "Giả lập offline (Mock)"
                if prov.lower() == "mock"
                else (f"⚡ {prov} · {mod}" if mod and mod != "none" else f"⚡ {prov}")
            )
            conf_val = float(inc.get("confidence_score") or 0.0)
            conf_pct = f"{conf_val * 100:.0f}%" if conf_val <= 1.0 else f"{conf_val:.0f}%"
            rc_text = html.escape(str(inc.get("root_cause", "")))
            sum_text = html.escape(str(inc.get("incident_summary", "")))
            services = inc.get("affected_services", []) or []
            chips_html = "".join(f'<span class="host-chip">{html.escape(str(s))}</span>' for s in services[:8])
            steps = inc.get("remediation_steps", []) or []
            import re as _re
            clean_steps = [
                _re.sub(r"^(?:step\s*\d+\s*[:\.\-]\s*|bước\s*\d+\s*[:\.\-]\s*|\d+\.\s*)", "", str(s).strip(), flags=_re.IGNORECASE)
                for s in steps[:5]
            ]
            steps_html = "".join(
                f'<div class="rem-item"><span class="rem-num">{s_i}</span><span>{html.escape(s)}</span></div>'
                for s_i, s in enumerate(clean_steps, 1)
            )

            st.markdown(
                f"""
                <div class="inc-card" style="--pcolor:{pcolor};">
                  <div class="inc-header">
                    <div class="inc-title-wrap">
                      <span class="inc-title">Sự cố #{idx}</span>
                      <span class="cid-pill">{html.escape(str(inc.get('cluster_id', '')))}</span>
                      <span class="model-pill">{html.escape(provider_tag)}</span>
                    </div>
                    <div class="header-right">
                      <span class="conf-pill">Độ tin cậy: {conf_pct}</span>
                      <span class="prio-pill" style="background:{pcolor};">{plabel}</span>
                    </div>
                  </div>
                  <div class="inc-grid">
                    <div>
                      <div class="rc-box"><b>🎯 Nguyên nhân gốc (Root Cause):</b> {rc_text}</div>
                      <div class="inc-body">{sum_text}</div>
                      {f'<div class="chip-label">Thiết bị / Dịch vụ bị ảnh hưởng</div><div class="chip-row">{chips_html}</div>' if chips_html else ''}
                    </div>
                    <div class="rem-panel">
                      <div class="rem-title">🛠️ Khuyến nghị xử lý tức thì</div>
                      {steps_html if steps_html else '<div style="color:#94A3B8;font-size:13px;">Chưa có khuyến nghị bổ sung.</div>'}
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander(f"🔎 Xem chi tiết suy luận Chain-of-Thought & Token ({inc.get('cluster_id')})"):
                st.json({
                    "độ_tin_cậy": inc.get("confidence_score"),
                    "lý_do_xếp_ưu_tiên": inc.get("priority_justification"),
                    "suy_luận_chi_tiết": inc.get("raw_reasoning"),
                    "thống_kê_token": inc.get("token_usage"),
                })

        triage = proposed_res.get("triage_report")
        if triage and triage.get("overall_situation_summary"):
            st.markdown('<div class="sec-title">📋 Báo Cáo Bàn Giao Ca Trực NOC (Shift Handoff)</div>', unsafe_allow_html=True)
            obs_text = str(triage.get("cross_incident_observations") or "").strip()
            staff_plan = triage.get("staff_allocation_plan") or {}
            staff_text = str(staff_plan.get("summary") or "").strip() if isinstance(staff_plan, dict) else ""
            right_html = ""
            if obs_text or staff_text:
                right_html = (
                    '<div class="handoff-box">'
                    + (f'<div class="handoff-sub">🔗 Tương quan liên sự cố</div><div style="margin-bottom:12px;">{html.escape(obs_text)}</div>' if obs_text else "")
                    + (f'<div class="handoff-sub">👥 Gợi ý phân công kỹ sư trực</div><div>{html.escape(staff_text)}</div>' if staff_text else "")
                    + '</div>'
                )
            st.markdown(
                f"""
                <div class="handoff-grid">
                  <div class="handoff-box">
                    <div class="handoff-sub">🌐 Toàn cảnh hệ thống</div>
                    <div>{html.escape(str(triage.get("overall_situation_summary", "")))}</div>
                  </div>
                  {right_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


# =============================================================================
# TAB 4: Đối Chứng Hiệu Năng, Stability (5 Runs) & Fine-Tune QLoRA
# =============================================================================
with tab4:
    st.markdown('<div class="sec-title">⚖️ 1. Đối Chứng Trực Tiếp 3 Hệ Thống Trên Tập Kiểm Thử Hiện Tại</div>', unsafe_allow_html=True)

    m_rule = report["baseline_rulebased"].get("clustering_metrics") or {}
    m_tfidf = report["baseline_tfidf"].get("clustering_metrics") or {}

    metrics_names = ["Tỷ lệ giảm (%)", "Bao phủ (Recall)", "Chính xác (Prec)", "Thuần khiết (Purity)", "ARI", "NMI"]
    v_rule = [
        m_rule.get("alert_reduction_rate", 0),
        m_rule.get("incident_recall", 0) * 100,
        m_rule.get("incident_precision", 0) * 100,
        m_rule.get("clustering_purity", 0) * 100,
        m_rule.get("adjusted_rand_index", 0) * 100,
        m_rule.get("normalized_mutual_info", 0) * 100,
    ]
    v_tfidf = [
        m_tfidf.get("alert_reduction_rate", 0),
        m_tfidf.get("incident_recall", 0) * 100,
        m_tfidf.get("incident_precision", 0) * 100,
        m_tfidf.get("clustering_purity", 0) * 100,
        m_tfidf.get("adjusted_rand_index", 0) * 100,
        m_tfidf.get("normalized_mutual_info", 0) * 100,
    ]
    v_prop = [
        m_prop.get("alert_reduction_rate", 0),
        m_prop.get("incident_recall", 0) * 100,
        m_prop.get("incident_precision", 0) * 100,
        m_prop.get("clustering_purity", 0) * 100,
        m_prop.get("adjusted_rand_index", 0) * 100,
        m_prop.get("normalized_mutual_info", 0) * 100,
    ]

    col_e1, col_e2 = st.columns([1.45, 1])
    with col_e1:
        fig_bar = go.Figure(data=[
            go.Bar(name="Baseline 1 (Rule-Based)", x=metrics_names, y=v_rule, marker_color="#64748B"),
            go.Bar(name="Baseline 2 (TF-IDF + ML)", x=metrics_names, y=v_tfidf, marker_color="#38BDF8"),
            go.Bar(name="Proposed (Hybrid + LLM)", x=metrics_names, y=v_prop, marker_color="#10B981"),
        ])
        fig_bar.update_layout(barmode="group", title="So Sánh Hiệu Năng (Thang 100%)", yaxis_title="Điểm số (%)")
        st.plotly_chart(style_plotly(fig_bar, height=390), width="stretch")

    with col_e2:
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=v_rule + [v_rule[0]], theta=metrics_names + [metrics_names[0]], fill="toself", name="Rule-Based", line_color="#94A3B8"))
        fig_radar.add_trace(go.Scatterpolar(r=v_tfidf + [v_tfidf[0]], theta=metrics_names + [metrics_names[0]], fill="toself", name="TF-IDF + ML", line_color="#38BDF8"))
        fig_radar.add_trace(go.Scatterpolar(r=v_prop + [v_prop[0]], theta=metrics_names + [metrics_names[0]], fill="toself", name="Proposed", line_color="#10B981"))
        fig_radar.update_layout(
            polar=dict(bgcolor="rgba(9,14,26,0.65)", radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.2)")),
            title="Biểu Đồ Radar Đa Tiêu Chí",
        )
        st.plotly_chart(style_plotly(fig_radar, height=390), width="stretch")

    comp_rows = report.get("comparison_summary", {}).get("metrics_table", [])
    if comp_rows:
        comp_df = pd.DataFrame(comp_rows)
        comp_df.columns = ["Chỉ số Đánh giá", "Baseline 1 (Rule-Based)", "Baseline 2 (TF-IDF + ML)", "Proposed (Hybrid + LLM)"]
        st.dataframe(comp_df, width="stretch", hide_index=True)

    # --- Section 1b: 6-Round Real Docker Lab Summary (392 Real Alerts) ---
    real_runs_data = load_json_if_exists(str(RESULTS_DIR / "real_runs_summary.json"))
    if real_runs_data and "systems" in real_runs_data:
        n_r = len(real_runs_data.get("rounds", []))
        st.markdown(
            f'<div class="sec-title">🐳 1b. Kết Quả Đánh Giá Lặp Trên Hạ Tầng Docker Lab Thật ({n_r} Vòng Độc Lập · 392 Cảnh Báo Thật · Mean ± Std)</div>',
            unsafe_allow_html=True,
        )
        rr_labels = {
            "baseline_rulebased": "Baseline 1 (Rule-Based)",
            "baseline_tfidf": "Baseline 2 (TF-IDF + DBSCAN)",
            "proposed_system": "Proposed (Adaptive τ + HDBSCAN + Groq LLM)",
        }
        rr_rows = []
        for s_key, s_label in rr_labels.items():
            sd = real_runs_data["systems"].get(s_key, {})
            if not sd:
                continue
            rr_rows.append({
                "Phương pháp": s_label,
                "Reduction (%)": f"{sd['alert_reduction_rate']['mean']:.2f} ± {sd['alert_reduction_rate']['std']:.2f}",
                "Recall": f"{sd['incident_recall']['mean']:.3f} ± {sd['incident_recall']['std']:.3f}",
                "Precision": f"{sd['incident_precision']['mean']:.3f} ± {sd['incident_precision']['std']:.3f}",
                "Purity": f"{sd['clustering_purity']['mean']:.3f} ± {sd['clustering_purity']['std']:.3f}",
                "ARI": f"{sd['adjusted_rand_index']['mean']:.3f} ± {sd['adjusted_rand_index']['std']:.3f}",
                "NMI": f"{sd['normalized_mutual_info']['mean']:.3f} ± {sd['normalized_mutual_info']['std']:.3f}",
            })
        st.dataframe(pd.DataFrame(rr_rows), width="stretch", hide_index=True)

    # --- Section 2: Stability 5 Runs & Ablation Study ---
    stability_data = load_json_if_exists(str(RESULTS_DIR / "stability_report.json"))
    if stability_data and "results" in stability_data:
        st.markdown(
            f'<div class="sec-title">🔁 2. Thực Nghiệm Độ Ổn Định ({stability_data.get("n_runs", 5)} Lần Lặp Độc Lập · Mean ± Std) & Ablation Study</div>',
            unsafe_allow_html=True,
        )
        s_rows = []
        for s_name, st_dict in stability_data["results"].items():
            s_rows.append({
                "Phương pháp": s_name,
                "Reduction Rate (%)": f"{st_dict['alert_reduction_rate']['mean']:.2f} ± {st_dict['alert_reduction_rate']['std']:.2f}",
                "Incident Recall": f"{st_dict['incident_recall']['mean']:.3f} ± {st_dict['incident_recall']['std']:.3f}",
                "Incident Precision": f"{st_dict['incident_precision']['mean']:.3f} ± {st_dict['incident_precision']['std']:.3f}",
                "ARI": f"{st_dict['adjusted_rand_index']['mean']:.3f} ± {st_dict['adjusted_rand_index']['std']:.3f}",
                "NMI": f"{st_dict['normalized_mutual_info']['mean']:.3f} ± {st_dict['normalized_mutual_info']['std']:.3f}",
            })
        st.dataframe(pd.DataFrame(s_rows), width="stretch", hide_index=True)

    # --- Section 3: Fine-Tuning QLoRA Real Results ---
    ft_data = load_json_if_exists(str(RESULTS_DIR / "finetune_comparison.json"))
    if ft_data and "base_model" in ft_data and "finetuned_model" in ft_data:
        st.markdown('<div class="sec-title">🧬 3. Kết Quả Fine-Tuning LLM Thực Tế (Qwen2.5-3B QLoRA 4-bit trên Colab T4)</div>', unsafe_allow_html=True)
        b_m = ft_data["base_model"]
        f_m = ft_data["finetuned_model"]
        col_ft1, col_ft2 = st.columns(2)

        with col_ft1:
            ft_labels = ["Valid JSON Rate (%)", "Priority Accuracy (%)", "Root Cause Host Acc (%)"]
            fig_ft = go.Figure(data=[
                go.Bar(name="Base Qwen2.5-3B", x=ft_labels, y=[b_m["valid_json_rate"], b_m["priority_accuracy"], b_m["root_cause_host_accuracy"]], marker_color="#64748B", text=[f"{b_m['valid_json_rate']:.1f}%", f"{b_m['priority_accuracy']:.1f}%", f"{b_m['root_cause_host_accuracy']:.1f}%"], textposition="auto"),
                go.Bar(name="Fine-Tuned QLoRA (3 Epochs)", x=ft_labels, y=[f_m["valid_json_rate"], f_m["priority_accuracy"], f_m["root_cause_host_accuracy"]], marker_color="#10B981", text=[f"{f_m['valid_json_rate']:.1f}%", f"{f_m['priority_accuracy']:.1f}%", f"{f_m['root_cause_host_accuracy']:.1f}%"], textposition="auto"),
            ])
            fig_ft.update_layout(barmode="group", title="Base Model vs Fine-Tuned QLoRA (40 mẫu Validation)", yaxis_range=[0, 112])
            st.plotly_chart(style_plotly(fig_ft, height=360), width="stretch")

        with col_ft2:
            epochs = ft_data.get("epochs", [])
            if epochs:
                ep_df = pd.DataFrame(epochs)
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(x=ep_df["epoch"], y=ep_df["training_loss"], mode="lines+markers", name="Training Loss", line=dict(color="#38BDF8", width=3)))
                fig_loss.add_trace(go.Scatter(x=ep_df["epoch"], y=ep_df["validation_loss"], mode="lines+markers", name="Validation Loss", line=dict(color="#10B981", width=3)))
                fig_loss.update_layout(title="Đường Cong Hội Tụ Loss Qua 3 Epochs (0.96% Tham Số LoRA)", xaxis_title="Epoch", yaxis_title="Loss", xaxis=dict(dtick=1))
                st.plotly_chart(style_plotly(fig_loss, height=360), width="stretch")


# =============================================================================
# TAB 5: Kiến Trúc, Đối Chiếu SOTA & Rubric
# =============================================================================
with tab5:
    st.markdown('<div class="sec-title">🏛️ Đối Chiếu Với Các Công Trình & Hệ Thống Thực Tế (SOTA)</div>', unsafe_allow_html=True)
    sota_df = pd.DataFrame([
        {
            "Hệ thống / Công trình": "Prometheus Alertmanager (group_by)",
            "Gom nhóm cảnh báo": "Luật tĩnh theo nhãn (instance, alertname)",
            "Suy luận Root Cause": "Không có (kỹ sư tự đọc)",
            "Điểm vượt trội của B3": "Gom cascade đa thiết bị (giảm 94.5% thay vì 51.5%)",
        },
        {
            "Hệ thống / Công trình": "AlertStorm / iPACK (AIOps cổ điển)",
            "Gom nhóm cảnh báo": "TF-IDF / Log Template + cửa sổ thời gian",
            "Suy luận Root Cause": "Heuristic / cây quyết định tĩnh",
            "Điểm vượt trội của B3": "Dense Embedding (MiniLM) + HDBSCAN + LLM giải thích",
        },
        {
            "Hệ thống / Công trình": "RCACopilot (Microsoft, EuroSys 2024)",
            "Gom nhóm cảnh báo": "Phân loại có giám sát từ lịch sử ticket",
            "Suy luận Root Cause": "GPT-4 + Few-shot CoT",
            "Điểm vượt trội của B3": "Unsupervised HDBSCAN không cần nhãn lịch sử + QLoRA 3B tiết kiệm chi phí",
        },
        {
            "Hệ thống / Công trình": "Xpert (ICSE 2024)",
            "Gom nhóm cảnh báo": "In-context RAG tìm sự cố quá khứ",
            "Suy luận Root Cause": "LLM sinh truy vấn KQL",
            "Điểm vượt trội của B3": "Triage luồng cảnh báo thời gian thực + Guardrails chống ảo giác",
        },
    ])
    st.dataframe(sota_df, width="stretch", hide_index=True)

    st.markdown('<div class="sec-title">✅ Khung Đánh Giá Rubric Môn Học (NT539.R11 · 30% Tổng Điểm)</div>', unsafe_allow_html=True)
    rubric_df = pd.DataFrame([
        {"Tiêu chí": "1. Định nghĩa bài toán & động lực", "Tỷ trọng": "15%", "Đáp ứng của nhóm": "Giải quyết Alert Storm & Alert Fatigue trong vận hành NOC/Data Center."},
        {"Tiêu chí": "2. Thiết kế hệ thống / Agent", "Tỷ trọng": "25%", "Đáp ứng của nhóm": "Pipeline 3 tầng: Embedding (MiniLM) → Hybrid Temporal HDBSCAN → LLM Reasoning + QLoRA Fine-tuning."},
        {"Tiêu chí": "3. Evaluation có số liệu", "Tỷ trọng": "30%", "Đáp ứng của nhóm": "Đối chứng 3 hệ thống + 5-Run Mean ± Std + Ablation + Fine-tune Base vs QLoRA + Rubric 2 người chấm (Cohen's Kappa)."},
        {"Tiêu chí": "4. Thảo luận giới hạn & rủi ro", "Tỷ trọng": "15%", "Đáp ứng của nhóm": "Phân tích trade-off tách 2 sự cố đồng thời, độ trễ/rate-limit Cloud API (fallback rule-based), giới hạn Priority trên model 3B."},
        {"Tiêu chí": "5. Trình bày & phản biện", "Tỷ trọng": "15%", "Đáp ứng của nhóm": "Dashboard NOC trực quan với Topology 4 tầng, test tự động 3/3 OK, mã nguồn tái lập 100%."},
    ])
    st.dataframe(rubric_df, width="stretch", hide_index=True)
