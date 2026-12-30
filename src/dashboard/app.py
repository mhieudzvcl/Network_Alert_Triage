# -*- coding: utf-8 -*-
"""
AIOps Alert Triage Command Center — Streamlit Dashboard (Đề tài B3)
===================================================================

Giao diện NOC tối giản, rõ ràng, tối ưu khả năng đọc nhanh cho hệ thống:
Gom nhóm, Xếp ưu tiên và Tóm tắt Cảnh báo Mạng bằng Hybrid Clustering + LLM.
"""

from __future__ import annotations

import html
import json
import logging
import re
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
    page_title="AIOps NOC Dashboard · Đề tài B3",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)
RESULTS_DIR = _PROJECT_ROOT / "results"

# -----------------------------------------------------------------------------
# Custom CSS — Clean Modern Dark NOC Dashboard (Grafana / Linear Style)
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    --bg-canvas: #0B101B;
    --bg-panel: #111827;
    --bg-inset: #0D1320;
    --border-subtle: #1F2937;
    --border-hover: #334155;
    --text-primary: #F9FAFB;
    --text-secondary: #9CA3AF;
    --text-muted: #6B7280;
    --blue: #3B82F6;
    --green: #10B981;
    --amber: #F59E0B;
    --red: #EF4444;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background-color: var(--bg-canvas);
    color: var(--text-primary);
}

.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1440px;
}

header[data-testid="stHeader"] {
    background: rgba(11, 16, 27, 0.85);
    backdrop-filter: blur(8px);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0E1422;
    border-right: 1px solid var(--border-subtle);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem !important;
}

/* Compact Top Bar */
.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 14px;
}
.topbar-title {
    font-size: 20px;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.3px;
    line-height: 1.2;
}
.topbar-sub {
    font-size: 12.5px;
    color: var(--text-secondary);
    margin-top: 3px;
}
.topbar-badges {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #6EE7B7;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 999px;
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
}
.meta-pill {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-secondary);
    background: var(--bg-inset);
    border: 1px solid var(--border-subtle);
    padding: 5px 12px;
    border-radius: 999px;
}

/* KPI Strip */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
}
.kpi-grid-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.kpi-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
@media (max-width: 1100px) {
    .kpi-grid, .kpi-grid-4, .kpi-grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px 16px;
    transition: border-color 0.15s ease;
}
.kpi-card:hover {
    border-color: var(--border-hover);
}
.kpi-label {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.45px;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 26px;
    font-weight: 800;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    letter-spacing: -0.4px;
}
.kpi-value-accent {
    color: var(--valcolor, #F9FAFB);
}
.kpi-foot {
    font-size: 11.5px;
    color: var(--text-muted);
    margin-top: 5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: var(--bg-panel);
    padding: 5px;
    border-radius: 10px;
    border: 1px solid var(--border-subtle);
    margin-bottom: 14px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 7px;
    padding: 8px 16px;
    font-weight: 600;
    font-size: 13px;
    color: var(--text-secondary);
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: #1E293B !important;
    color: #F9FAFB !important;
    border: 1px solid #334155 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Section Heading */
.sec-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin: 12px 0 10px 0;
    padding-bottom: 7px;
    border-bottom: 1px solid var(--border-subtle);
}
.sec-title {
    font-size: 15.5px;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.15px;
}
.sec-sub {
    font-size: 12px;
    color: var(--text-secondary);
}

/* Sidebar info box */
.sb-info {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 12.5px;
    color: var(--text-secondary);
    line-height: 1.65;
    margin-top: 8px;
}
.sb-info b { color: var(--text-primary); }

/* Incident Detail Card — Clean Executive 2-Column */
.inc-card {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-left: 4px solid var(--pcolor, #3B82F6);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 12px;
}
.inc-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--border-subtle);
}
.inc-left {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.inc-title {
    font-size: 16px;
    font-weight: 700;
    color: var(--text-primary);
}
.mono-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 600;
    color: #93C5FD;
    background: rgba(59, 130, 246, 0.12);
    border: 1px solid rgba(59, 130, 246, 0.28);
    padding: 2px 8px;
    border-radius: 6px;
}
.subtle-badge {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text-secondary);
    background: var(--bg-inset);
    border: 1px solid var(--border-subtle);
    padding: 3px 9px;
    border-radius: 999px;
}
.prio-badge {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 6px;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.3px;
    color: #FFFFFF;
}
.inc-grid {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 18px;
    align-items: start;
}
@media (max-width: 960px) {
    .inc-grid { grid-template-columns: 1fr; }
}
.rc-callout {
    background: var(--bg-inset);
    border: 1px solid #263449;
    border-left: 3px solid #10B981;
    border-radius: 8px;
    padding: 10px 13px;
    font-size: 13.5px;
    line-height: 1.5;
    color: #ECFDF5;
    margin-bottom: 10px;
}
.inc-summary {
    font-size: 13.5px;
    line-height: 1.62;
    color: #D1D5DB;
    margin-bottom: 12px;
}
.field-lbl {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: var(--text-muted);
    margin-bottom: 6px;
}
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.host-chip {
    background: var(--bg-inset);
    border: 1px solid #2A3950;
    color: #93C5FD;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
}
.rem-panel {
    background: var(--bg-inset);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 13px 15px;
}
.rem-item {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    margin-bottom: 9px;
    font-size: 13px;
    line-height: 1.5;
    color: #E5E7EB;
}
.rem-item:last-child { margin-bottom: 0; }
.rem-num {
    flex-shrink: 0;
    width: 20px;
    height: 20px;
    border-radius: 6px;
    background: rgba(59, 130, 246, 0.16);
    color: #93C5FD;
    font-size: 11px;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 1px;
}

/* Architecture Cards & Handoff */
.pipe-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
}
@media (max-width: 960px) {
    .pipe-grid { grid-template-columns: 1fr; }
}
.pipe-card {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-top: 3px solid var(--accent, #3B82F6);
    border-radius: 12px;
    padding: 15px 17px;
}
.pipe-step {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.55px;
    color: var(--accent, #3B82F6);
    margin-bottom: 4px;
}
.pipe-name {
    font-size: 15px;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 8px;
}
.pipe-list {
    margin: 0;
    padding-left: 16px;
    font-size: 12.8px;
    line-height: 1.6;
    color: #D1D5DB;
}

.handoff-grid {
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 12px;
    margin-top: 8px;
}
@media (max-width: 960px) {
    .handoff-grid { grid-template-columns: 1fr; }
}
.handoff-box {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 14px 16px;
    color: #D1D5DB;
    font-size: 13px;
    line-height: 1.6;
}
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

@st.cache_data
def get_sample_benchmark_data(scenario_name: str) -> pd.DataFrame:
    """Sinh dữ liệu mẫu tái lập được cho 1 kịch bản hoặc toàn bộ benchmark."""
    gen = AlertGenerator(seed=42, noise_ratio=0.15)
    if scenario_name == "ALL_BENCHMARK":
        return gen.generate_full_benchmark()
    return gen.generate_single_scenario(scenario_name)


def load_json_if_exists(path_str: str) -> Optional[Any]:
    """Đọc file JSON trực tiếp từ đĩa (luôn mới nhất)."""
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


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    """Áp dụng giao diện tối đồng nhất, gọn mắt, không đè chữ cho mọi biểu đồ Plotly."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0D1320",
        font=dict(family="Inter, sans-serif", color="#E5E7EB", size=12),
        title=dict(font=dict(size=14, color="#F9FAFB"), x=0.02, xanchor="left", y=0.96),
        height=height,
        margin=dict(l=24, r=20, t=46, b=56),
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5),
        ),
    )
    fig.update_xaxes(gridcolor="#1F2937", zerolinecolor="#374151")
    fig.update_yaxes(gridcolor="#1F2937", zerolinecolor="#374151")
    return fig


def render_chart(fig: go.Figure, height: int = 360, show_legend: Optional[bool] = None) -> None:
    """Hiển thị biểu đồ Plotly chuẩn Streamlit 1.50+, không cảnh báo deprecation và không đè toolbar."""
    styled = style_plotly(fig, height=height)
    if show_legend is not None:
        styled.update_layout(showlegend=show_legend)
    st.plotly_chart(styled, config={"displayModeBar": False})


def section_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<span class="sec-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<div class="sec-head"><span class="sec-title">{html.escape(title)}</span>{sub_html}</div>',
        unsafe_allow_html=True,
    )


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
    """Tạo sơ đồ Topology 4 tầng sạch sẽ, dễ đọc (tự nhận diện Docker Lab thật vs Benchmark)."""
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
            ("border", "TẦNG 1 · GATEWAY & ĐIỀU HÀNH AIOPS", 56),
            ("routers", "TẦNG 2 · REVERSE PROXY & GIÁM SÁT LÕI", 156),
            ("switches", "TẦNG 3 · BACKEND API & EXPORTERS", 260),
            ("servers", "TẦNG 4 · CƠ SỞ DỮ LIỆU, CACHE & DNS", 368),
        ]
        if is_real_lab
        else [
            ("border", "TẦNG 1 · BIÊN MẠNG (ISP BORDER)", 56),
            ("routers", "TẦNG 2 · ĐỊNH TUYẾN LÕI & BIÊN", 156),
            ("switches", "TẦNG 3 · CHUYỂN MẠCH PHÂN PHỐI", 260),
            ("servers", "TẦNG 4 · MÁY CHỦ & DỊCH VỤ", 368),
        ]
    )

    width = 1140
    height = 446
    positions: Dict[str, tuple] = {}
    node_meta: Dict[str, Dict[str, Any]] = {}

    for cat, _, y in tiers:
        devices = list(active_topo.get(cat, {}).keys())
        n = max(len(devices), 1)
        margin_x = 64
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
        "critical": ("#EF4444", "#2B1114", "#FCA5A5"),
        "warning": ("#F59E0B", "#2B1E0A", "#FDE68A"),
        "info": ("#3B82F6", "#0F223D", "#93C5FD"),
        "healthy": ("#10B981", "#0B2620", "#6EE7B7"),
    }

    edge_svg = []
    for src, dst in edges:
        x1, y1 = positions[src]
        x2, y2 = positions[dst]
        mid_y = (y1 + y2) / 2
        is_err = sev_by_inst.get(src) == "critical" or sev_by_inst.get(dst) == "critical"
        stroke = "#EF4444" if is_err else "#334155"
        opacity = "0.65" if is_err else "0.55"
        dash = 'stroke-dasharray="5,4"' if is_err else ""
        edge_svg.append(
            f'<path d="M {x1} {y1} C {x1} {mid_y}, {x2} {mid_y}, {x2} {y2}" '
            f'fill="none" stroke="{stroke}" stroke-width="1.6" opacity="{opacity}" {dash}/>'
        )

    node_svg = []
    for dev, (x, y) in positions.items():
        cat = node_meta[dev]["cat"]
        info = node_meta[dev]["info"]
        status = sev_by_inst.get(dev, "healthy")
        cnt = count_by_inst.get(dev, 0)
        fill_c, dark_c, stroke_c = color_map[status]
        top_a = top_alert_by_inst.get(dev, "Bình thường")
        tooltip = html.escape(
            f"{dev} | {info.get('role', cat)}"
            + (f" | {cnt} cảnh báo ({top_a})" if cnt > 0 else " | Hoạt động bình thường")
        )

        if cat == "border":
            icon = (
                f'<path d="M -20 7 C -26 7 -28 -2 -20 -5 C -18 -14 -5 -16 0 -10 '
                f'C 7 -16 20 -12 20 -3 C 26 -1 26 7 18 7 Z" '
                f'fill="{dark_c}" stroke="{fill_c}" stroke-width="2"/>'
            )
        elif cat == "routers":
            icon = (
                f'<circle cx="0" cy="0" r="17" fill="{dark_c}" stroke="{fill_c}" stroke-width="2.1"/>'
                f'<path d="M -8 -8 L 8 8 M 8 -8 L -8 8" stroke="{stroke_c}" stroke-width="1.8"/>'
                f'<circle cx="0" cy="0" r="3.6" fill="{fill_c}"/>'
            )
        elif cat == "switches":
            icon = (
                f'<rect x="-20" y="-12" width="40" height="24" rx="5" fill="{dark_c}" stroke="{fill_c}" stroke-width="2"/>'
                f'<path d="M -12 -4 L 10 -4 M 6 -7 L 12 -4 L 6 -1" fill="none" stroke="{stroke_c}" stroke-width="1.6"/>'
                f'<path d="M 12 4 L -10 4 M -6 1 L -12 4 L -6 7" fill="none" stroke="{stroke_c}" stroke-width="1.6"/>'
            )
        else:
            icon = (
                f'<rect x="-14" y="-16" width="28" height="32" rx="4" fill="{dark_c}" stroke="{fill_c}" stroke-width="2"/>'
                f'<line x1="-9" y1="-8" x2="9" y2="-8" stroke="{stroke_c}" stroke-width="1.8"/>'
                f'<line x1="-9" y1="-1" x2="9" y2="-1" stroke="{stroke_c}" stroke-width="1.8"/>'
                f'<line x1="-9" y1="6" x2="9" y2="6" stroke="{stroke_c}" stroke-width="1.8"/>'
                f'<circle cx="6" cy="11.5" r="2" fill="{fill_c}"/>'
            )

        badge = ""
        if cnt > 0:
            badge = (
                f'<circle cx="18" cy="-15" r="9" fill="{fill_c}" stroke="#111827" stroke-width="1.6"/>'
                f'<text x="18" y="-11.8" text-anchor="middle" fill="#FFFFFF" font-size="9.5" font-weight="700">{cnt}</text>'
            )

        node_svg.append(
            f'<g transform="translate({x}, {y})" style="cursor:pointer;">'
            f'<title>{tooltip}</title>'
            f'{icon}{badge}'
            f'<text x="0" y="29" text-anchor="middle" fill="#E5E7EB" font-size="11" font-weight="600">{dev}</text>'
            f'</g>'
        )

    tier_labels = "".join(
        f'<text x="16" y="{y - 24}" fill="#6B7280" font-size="9.5" font-weight="700" letter-spacing="0.7">{label}</text>'
        f'<line x1="14" y1="{y - 18}" x2="{width - 14}" y2="{y - 18}" stroke="#1F2937" stroke-width="1"/>'
        for _, label, y in tiers
    )

    topo_title = (
        "Sơ đồ Topology Hạ tầng Docker Lab Thật (13 Containers · 172.28.0.0/16)"
        if is_real_lab
        else "Sơ đồ Topology Mạng Doanh nghiệp (4 Tầng · 21 Thiết bị)"
    )

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <style>
        html, body {{
          margin: 0; padding: 0; overflow: hidden; background: transparent;
          font-family: Inter, system-ui, -apple-system, sans-serif;
        }}
      </style>
    </head>
    <body>
      <div style="background:#111827;border:1px solid #1F2937;border-radius:12px;padding:12px 16px;box-sizing:border-box;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
          <span style="color:#F9FAFB;font-weight:700;font-size:13.5px;">{topo_title}</span>
          <span style="font-size:11.5px;color:#9CA3AF;">
            <span style="color:#EF4444;">●</span> Critical &nbsp;&nbsp;
            <span style="color:#F59E0B;">●</span> Warning &nbsp;&nbsp;
            <span style="color:#3B82F6;">●</span> Info &nbsp;&nbsp;
            <span style="color:#10B981;">●</span> Bình thường &nbsp;&nbsp;
            <span style="color:#6B7280;">(Rê chuột lên thiết bị để xem chi tiết)</span>
          </span>
        </div>
        <svg viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet" style="width:100%;height:438px;display:block;margin:0 auto;">
          {tier_labels}
          {''.join(edge_svg)}
          {''.join(node_svg)}
        </svg>
      </div>
    </body>
    </html>
    """


def render_incident_card(idx: int, inc: Dict[str, Any], show_cot: bool = True) -> None:
    """Hiển thị 1 thẻ sự cố NOC sạch sẽ, 2 cột dễ đọc."""
    prio_styles = {
        "P1": ("#EF4444", "P1 · KHẨN CẤP"),
        "P2": ("#F97316", "P2 · CAO"),
        "P3": ("#EAB308", "P3 · TRUNG BÌNH"),
        "P4": ("#3B82F6", "P4 · THẤP"),
    }
    prio = str(inc.get("priority", "P3")).upper()
    pcolor, plabel = prio_styles.get(prio, ("#3B82F6", prio))
    prov = str(inc.get("llm_provider") or "LLM")
    mod = str(inc.get("llm_model") or "")
    provider_tag = (
        "Mock (Offline)"
        if prov.lower() == "mock"
        else (f"{prov.upper()} · {mod}" if mod and mod != "none" else prov.upper())
    )
    conf_val = float(inc.get("confidence_score") or 0.0)
    conf_pct = f"{conf_val * 100:.0f}%" if conf_val <= 1.0 else f"{conf_val:.0f}%"
    rc_text = html.escape(str(inc.get("root_cause", "")))
    sum_text = html.escape(str(inc.get("incident_summary", "")))
    services = inc.get("affected_services", []) or []
    chips_html = "".join(f'<span class="host-chip">{html.escape(str(s))}</span>' for s in services[:10])
    steps = inc.get("remediation_steps", []) or []
    clean_steps = [
        re.sub(r"^(?:step\s*\d+\s*[:\.\-]\s*|bước\s*\d+\s*[:\.\-]\s*|\d+\.\s*)", "", str(s).strip(), flags=re.IGNORECASE)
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
            <div class="inc-left">
              <span class="inc-title">Sự cố #{idx}</span>
              <span class="mono-badge">{html.escape(str(inc.get('cluster_id', '')))}</span>
              <span class="subtle-badge">{html.escape(provider_tag)}</span>
            </div>
            <div class="inc-left">
              <span class="subtle-badge">Độ tin cậy: {conf_pct}</span>
              <span class="prio-badge" style="background:{pcolor};">{plabel}</span>
            </div>
          </div>
          <div class="inc-grid">
            <div>
              <div class="rc-callout"><b>Nguyên nhân gốc (Root Cause):</b> {rc_text}</div>
              <div class="inc-summary">{sum_text}</div>
              {f'<div class="field-lbl">Thiết bị / Dịch vụ bị ảnh hưởng</div><div class="chip-row">{chips_html}</div>' if chips_html else ''}
            </div>
            <div class="rem-panel">
              <div class="field-lbl" style="color:#93C5FD;margin-bottom:9px;">Khuyến nghị xử lý</div>
              {steps_html if steps_html else '<div style="color:#9CA3AF;font-size:13px;">Chưa có khuyến nghị bổ sung.</div>'}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if show_cot:
        with st.expander(f"Xem chuỗi suy luận Chain-of-Thought & Token ({inc.get('cluster_id')})"):
            st.json({
                "độ_tin_cậy": inc.get("confidence_score"),
                "lý_do_xếp_ưu_tiên": inc.get("priority_justification"),
                "suy_luận_chi_tiết": inc.get("raw_reasoning"),
                "thống_kê_token": inc.get("token_usage"),
            })


# -----------------------------------------------------------------------------
# Sidebar — Tối giản, Chỉ hiện tham số liên quan đến chế độ đang chọn
# -----------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div style="padding:2px 0 6px 0;">
      <div style="font-size:17px;font-weight:800;color:#F9FAFB;letter-spacing:-0.2px;">AIOps Control</div>
      <div style="font-size:12px;color:#9CA3AF;margin-top:2px;">NT539.R11 · Đề tài B3</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.divider()

saved_report_path = RESULTS_DIR / "full_experiment_report.json"
live_alerts_path = RESULTS_DIR / "live_alerts.json"

MODE_SAVED = "Lab thật (Đã lưu · Groq)"
MODE_LIVE_REAL = "Lab thật (Chạy lại trực tiếp)"
MODE_BENCHMARK = "Benchmark (11 kịch bản)"

mode_options = [MODE_BENCHMARK]
if live_alerts_path.exists():
    mode_options.insert(0, MODE_LIVE_REAL)
if saved_report_path.exists():
    mode_options.insert(0, MODE_SAVED)

run_mode = st.sidebar.radio(
    "Nguồn dữ liệu & Chế độ",
    options=mode_options,
    index=0,
)

selected_scenario = "ALL_BENCHMARK"
alpha = 0.40
min_cluster_size = 4
llm_choice = "mock"
api_key = ""

def _build_aggregate_real_runs() -> Optional[tuple]:
    """Gộp toàn bộ các vòng Docker Lab trong results/real_runs/round_* (392 cảnh báo thật)."""
    real_runs_dir = RESULTS_DIR / "real_runs"
    summary_data = load_json_if_exists(str(RESULTS_DIR / "real_runs_summary.json"))
    if not real_runs_dir.exists() or not summary_data or "systems" not in summary_data:
        return None

    round_dirs = sorted(real_runs_dir.glob("round_*"))
    dfs: List[pd.DataFrame] = []
    global_labels: List[int] = []
    clusters_map: Dict[str, List[int]] = {}
    all_incidents: List[Dict[str, Any]] = []
    offset = 0
    next_cid = 0
    rule_clusters_total = 0

    for rdir in round_dirs:
        ap, gp, rp = rdir / "alerts.json", rdir / "ground_truth.json", rdir / "report.json"
        if not (ap.exists() and rp.exists()):
            continue
        r_df = _load_alerts_pair(ap, gp)
        r_rep = load_json_if_exists(str(rp))
        if r_df.empty or not r_rep:
            continue

        r_name = rdir.name
        r_df["round"] = r_name
        dfs.append(r_df)

        prop = r_rep.get("proposed_system", {})
        rule_clusters_total += int(r_rep.get("baseline_rulebased", {}).get("n_clusters", 0))

        local_to_global: Dict[int, int] = {}
        for lbl in prop.get("predicted_labels", []):
            if lbl == -1:
                global_labels.append(-1)
            else:
                if lbl not in local_to_global:
                    local_to_global[lbl] = next_cid
                    next_cid += 1
                global_labels.append(local_to_global[lbl])

        for cid_str, idxs in prop.get("clusters_map", {}).items():
            if cid_str == "-1":
                continue
            c_key = f"{r_name}·C{cid_str}"
            clusters_map[c_key] = [offset + i for i in idxs if 0 <= i < len(r_df)]

        for inc in prop.get("incidents", []):
            inc_copy = dict(inc)
            inc_copy["cluster_id"] = f"{r_name} · {inc.get('cluster_id', '')}"
            all_incidents.append(inc_copy)

        offset += len(r_df)

    if not dfs:
        return None

    merged_df = pd.concat(dfs, ignore_index=True)

    def _mean_metrics(sys_key: str) -> Dict[str, float]:
        sd = summary_data["systems"].get(sys_key, {})
        return {k: float(v["mean"]) for k, v in sd.items() if isinstance(v, dict) and "mean" in v}

    m_p = summary_data["systems"]["proposed_system"]
    m_r = summary_data["systems"]["baseline_rulebased"]
    m_t = summary_data["systems"]["baseline_tfidf"]

    def _fmt(d: Dict[str, Any], key: str, pct: bool = False) -> str:
        if pct:
            return f"{d[key]['mean']:.2f} ± {d[key]['std']:.2f}%"
        return f"{d[key]['mean']:.3f} ± {d[key]['std']:.3f}"

    metrics_table = [
        {"metric": "Alert Reduction Rate (%)", "rule": _fmt(m_r, "alert_reduction_rate", True), "tfidf": _fmt(m_t, "alert_reduction_rate", True), "proposed": _fmt(m_p, "alert_reduction_rate", True)},
        {"metric": "Incident Recall", "rule": _fmt(m_r, "incident_recall"), "tfidf": _fmt(m_t, "incident_recall"), "proposed": _fmt(m_p, "incident_recall")},
        {"metric": "Incident Precision", "rule": _fmt(m_r, "incident_precision"), "tfidf": _fmt(m_t, "incident_precision"), "proposed": _fmt(m_p, "incident_precision")},
        {"metric": "Clustering Purity", "rule": _fmt(m_r, "clustering_purity"), "tfidf": _fmt(m_t, "clustering_purity"), "proposed": _fmt(m_p, "clustering_purity")},
        {"metric": "Adjusted Rand Index (ARI)", "rule": _fmt(m_r, "adjusted_rand_index"), "tfidf": _fmt(m_t, "adjusted_rand_index"), "proposed": _fmt(m_p, "adjusted_rand_index")},
        {"metric": "Normalized Mutual Info (NMI)", "rule": _fmt(m_r, "normalized_mutual_info"), "tfidf": _fmt(m_t, "normalized_mutual_info"), "proposed": _fmt(m_p, "normalized_mutual_info")},
    ]

    agg_report: Dict[str, Any] = {
        "total_alerts": len(merged_df),
        "n_rounds": len(dfs),
        "proposed_system": {
            "n_alerts": len(merged_df),
            "n_clusters": len(clusters_map),
            "tau_seconds_used": 50.5,
            "predicted_labels": global_labels,
            "clusters_map": clusters_map,
            "incidents": all_incidents,
            "clustering_metrics": _mean_metrics("proposed_system"),
            "triage_report": {
                "overall_situation_summary": (
                    f"Tổng hợp {len(dfs)} vòng thu thập độc lập trên cụm 13 container Docker thật với tổng cộng "
                    f"{len(merged_df)} cảnh báo từ Prometheus/Alertmanager, gom thành {len(clusters_map)} cụm sự cố "
                    f"(giảm {m_p['alert_reduction_rate']['mean']:.2f}%, Precision 100%, Purity {m_p['clustering_purity']['mean']*100:.1f}%, "
                    f"ARI {m_p['adjusted_rand_index']['mean']:.3f} ± {m_p['adjusted_rand_index']['std']:.3f})."
                ),
            },
        },
        "baseline_rulebased": {
            "n_clusters": rule_clusters_total,
            "clustering_metrics": _mean_metrics("baseline_rulebased"),
        },
        "baseline_tfidf": {
            "n_clusters": rule_clusters_total,
            "clustering_metrics": _mean_metrics("baseline_tfidf"),
        },
        "comparison_summary": {"metrics_table": metrics_table},
    }
    return agg_report, merged_df


def _discover_saved_real_runs() -> List[Dict[str, Any]]:
    """Liệt kê tất cả các phiên Docker Lab đã lưu để chọn trên Sidebar."""
    entries: List[Dict[str, Any]] = []
    real_runs_dir = RESULTS_DIR / "real_runs"
    round_dirs = sorted(real_runs_dir.glob("round_*")) if real_runs_dir.exists() else []
    if len(round_dirs) > 1 and (RESULTS_DIR / "real_runs_summary.json").exists():
        total_a = 0
        for rd in round_dirs:
            rp = rd / "report.json"
            if rp.exists():
                d = load_json_if_exists(str(rp)) or {}
                total_a += int(d.get("total_alerts", 0))
        entries.append({
            "id": "ALL_REAL_ROUNDS",
            "label": f"Tất cả {len(round_dirs)} vòng ({total_a} alerts)",
            "kind": "aggregate",
        })
    for rd in round_dirs:
        rp = rd / "report.json"
        if rp.exists():
            d = load_json_if_exists(str(rp)) or {}
            na = int(d.get("total_alerts", 0))
            ari = (d.get("proposed_system", {}).get("clustering_metrics") or {}).get("adjusted_rand_index", 0.0)
            entries.append({
                "id": rd.name,
                "label": f"{rd.name} ({na} alerts · ARI {ari:.3f})",
                "kind": "round",
                "dir": rd,
            })
    if not entries and saved_report_path.exists():
        entries.append({
            "id": "DEFAULT_SAVED",
            "label": "Báo cáo đã lưu (full_experiment_report)",
            "kind": "default",
        })
    return entries


saved_runs_catalog = _discover_saved_real_runs()
selected_saved_run = saved_runs_catalog[0] if saved_runs_catalog else None

if run_mode == MODE_SAVED:
    if len(saved_runs_catalog) > 1:
        run_labels = [e["label"] for e in saved_runs_catalog]
        sel_run_label = st.sidebar.selectbox(
            "Chọn phiên Docker Lab đã lưu",
            options=run_labels,
            index=0,
        )
        selected_saved_run = next(e for e in saved_runs_catalog if e["label"] == sel_run_label)
    st.sidebar.markdown(
        """
        <div class="sb-info">
          <b>Chế độ trình chiếu nhanh</b><br/>
          Đọc trực tiếp kết quả LLM thật đã chạy trên dữ liệu Prometheus/Alertmanager Docker Lab.<br/>
          • Mặc định hiển thị <b>tổng hợp 6 vòng (392 alerts)</b>.<br/>
          • Có thể chọn lẻ từng vòng <code>round_01</code>–<code>round_06</code> ở trên.
        </div>
        """,
        unsafe_allow_html=True,
    )
    run_button = st.sidebar.button("Làm mới kết quả từ đĩa", type="primary", width="stretch")
else:
    if run_mode == MODE_BENCHMARK:
        available_scenarios = ["ALL_BENCHMARK"] + get_all_scenario_names()
        selected_scenario = st.sidebar.selectbox("Kịch bản sự cố", options=available_scenarios, index=0)

    llm_choice = st.sidebar.selectbox(
        "Mô hình LLM",
        options=["mock", "groq", "gemini", "openai", "ollama"],
        index=0,
    )
    if llm_choice in ["gemini", "groq", "openai"]:
        api_key = st.sidebar.text_input(
            f"API Key ({llm_choice.upper()})",
            type="password",
            placeholder="Để trống nếu đã cấu hình config/.env",
        )

    with st.sidebar.expander("Tham số phân cụm nâng cao", expanded=False):
        alpha = st.slider(
            "Trọng số ngữ nghĩa (α)",
            min_value=0.0,
            max_value=1.0,
            value=0.40,
            step=0.05,
            help="D = α·D_semantic + (1-α)·D_time (tối ưu: 0.40)",
        )
        min_cluster_size = st.number_input(
            "Kích thước cụm tối thiểu",
            min_value=2,
            max_value=10,
            value=4,
        )

    run_button = st.sidebar.button("Chạy phân tích", type="primary", width="stretch")

st.sidebar.divider()
st.sidebar.caption("Huỳnh Minh Hiếu (23520477)\nĐỗ Ngọc Tường Vân (23521770)")


# -----------------------------------------------------------------------------
# Nạp / Chạy Pipeline
# -----------------------------------------------------------------------------
saved_run_id = selected_saved_run["id"] if selected_saved_run else "NONE"
state_key = f"{run_mode}|{saved_run_id}|{selected_scenario}|{alpha:.2f}|{min_cluster_size}|{llm_choice}"


def _load_alerts_pair(alerts_path: Path, gt_path: Path) -> pd.DataFrame:
    raw_live = load_json_if_exists(str(alerts_path)) or []
    df_live = pd.DataFrame(raw_live)
    if df_live.empty:
        return df_live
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


def _load_live_alerts_df() -> pd.DataFrame:
    return _load_alerts_pair(live_alerts_path, RESULTS_DIR / "live_ground_truth.json")


def _find_matching_saved_alerts_df(target_count: Optional[int]) -> pd.DataFrame:
    """Tìm đúng tập cảnh báo thật khớp số lượng bản ghi với full_experiment_report.json."""
    if live_alerts_path.exists():
        cand = _load_live_alerts_df()
        if not cand.empty and (target_count is None or len(cand) == target_count):
            return cand
    real_runs_dir = RESULTS_DIR / "real_runs"
    if real_runs_dir.exists() and target_count is not None:
        for rdir in sorted(real_runs_dir.glob("round_*")):
            ap = rdir / "alerts.json"
            if ap.exists():
                cand = _load_alerts_pair(ap, rdir / "ground_truth.json")
                if len(cand) == target_count:
                    return cand
    return get_sample_benchmark_data("ALL_BENCHMARK")


if run_mode == MODE_LIVE_REAL:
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
        with st.spinner("Đang phân tích cảnh báo thật từ Prometheus/Alertmanager..."):
            results = pipeline.run_full_comparison(alerts_df)
            st.session_state["experiment_results"] = results
            st.session_state["alerts_df"] = alerts_df
            st.session_state["embeddings_2d"] = (
                project_embeddings_2d(pipeline.preprocessor.embeddings)
                if pipeline.preprocessor.embeddings is not None
                else None
            )
            st.session_state["state_key"] = state_key
elif run_mode == MODE_SAVED:
    if st.session_state.get("state_key") != state_key or run_button:
        loaded_rep, loaded_df = None, None
        if selected_saved_run and selected_saved_run["kind"] == "aggregate":
            agg = _build_aggregate_real_runs()
            if agg is not None:
                loaded_rep, loaded_df = agg
        elif selected_saved_run and selected_saved_run["kind"] == "round":
            rdir = selected_saved_run["dir"]
            loaded_rep = load_json_if_exists(str(rdir / "report.json"))
            loaded_df = _load_alerts_pair(rdir / "alerts.json", rdir / "ground_truth.json")
        else:
            loaded_rep = load_json_if_exists(str(saved_report_path))
            target_n = loaded_rep.get("total_alerts") if loaded_rep is not None else None
            loaded_df = _find_matching_saved_alerts_df(target_n)

        if loaded_rep is not None and loaded_df is not None and not loaded_df.empty:
            st.session_state["experiment_results"] = loaded_rep
            st.session_state["alerts_df"] = loaded_df
            prep = AlertPipeline(PipelineConfig(alpha=0.40, llm_provider="mock")).preprocessor
            prep.use_sentence_transformer = False
            prep.preprocess(loaded_df)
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
        with st.spinner("Đang chạy đối chứng 3 hệ thống (Rule-Based vs TF-IDF vs Proposed)..."):
            results = pipeline.run_full_comparison(alerts_df)
            st.session_state["experiment_results"] = results
            st.session_state["alerts_df"] = alerts_df
            st.session_state["embeddings_2d"] = (
                project_embeddings_2d(pipeline.preprocessor.embeddings)
                if pipeline.preprocessor.embeddings is not None
                else None
            )
            st.session_state["state_key"] = state_key

report = st.session_state["experiment_results"]
df = st.session_state["alerts_df"]
embeddings_2d = st.session_state.get("embeddings_2d")
proposed_res = report["proposed_system"]
m_prop = proposed_res.get("clustering_metrics") or {}
m_rule = report["baseline_rulebased"].get("clustering_metrics") or {}
m_tfidf = report["baseline_tfidf"].get("clustering_metrics") or {}


# -----------------------------------------------------------------------------
# Top Command Bar + 5 Minimal KPI Cards
# -----------------------------------------------------------------------------
tau_used = proposed_res.get("tau_seconds_used")
tau_suffix = f" · τ={tau_used:.0f}s" if isinstance(tau_used, (int, float)) else ""
if run_mode == MODE_LIVE_REAL:
    mode_tag = f"Docker Lab Thật · {llm_choice.upper()}{tau_suffix}"
    input_foot = "Prometheus & Alertmanager (Live)"
elif run_mode == MODE_SAVED:
    if selected_saved_run and selected_saved_run["kind"] == "aggregate":
        mode_tag = f"Docker Lab Thật · Tổng hợp {report.get('n_rounds', 6)} vòng · Groq LLM"
        input_foot = f"{report.get('n_rounds', 6)} vòng Prometheus & Alertmanager thật"
    else:
        r_lbl = selected_saved_run["id"] if selected_saved_run else "Đã lưu"
        mode_tag = f"Docker Lab Thật · {r_lbl} · Groq LLM{tau_suffix}"
        input_foot = f"Prometheus & Alertmanager ({r_lbl})"
else:
    mode_tag = f"Benchmark · {llm_choice.upper()} · α={alpha:.2f}{tau_suffix}"
    input_foot = "11 kịch bản + 15% nhiễu nền"

st.markdown(
    f"""
    <div class="topbar">
      <div>
        <div class="topbar-title">AIOps NOC Command Center</div>
        <div class="topbar-sub">Gom nhóm, xếp ưu tiên & phân tích nguyên nhân gốc cảnh báo mạng · Hybrid Embedding + Temporal HDBSCAN + LLM</div>
      </div>
      <div class="topbar-badges">
        <span class="status-pill"><span class="status-dot"></span>{html.escape(mode_tag)}</span>
        <span class="meta-pill">UIT · NT539.R11 · Đề tài B3</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

n_alerts = report.get("total_alerts", len(df))
n_clusters = proposed_res.get("n_clusters", 0)
red_rate = m_prop.get("alert_reduction_rate", 0.0)
ari_val = m_prop.get("adjusted_rand_index", 0.0)
nmi_val = m_prop.get("normalized_mutual_info", 0.0)
rule_ari = m_rule.get("adjusted_rand_index", 0.0)
rec_val = m_prop.get("incident_recall", 0.0) * 100.0
prec_val = m_prop.get("incident_precision", 0.0) * 100.0
ari_delta = f"NMI: {nmi_val:.3f} · gấp {ari_val / rule_ari:.1f}× Rule-Based" if rule_ari > 0.01 else f"NMI: {nmi_val:.3f} · Rule-Based: {rule_ari:.3f}"

st.markdown(
    f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Cảnh báo đầu vào</div>
        <div class="kpi-value">{n_alerts}</div>
        <div class="kpi-foot">{html.escape(input_foot)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Sự cố sau gom cụm</div>
        <div class="kpi-value">{n_clusters}</div>
        <div class="kpi-foot">Baseline Rule-Based: {report['baseline_rulebased'].get('n_clusters', 0)} cụm</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Tỷ lệ giảm tải</div>
        <div class="kpi-value kpi-value-accent" style="--valcolor:#10B981;">{red_rate:.1f}%</div>
        <div class="kpi-foot">Giảm {n_alerts - n_clusters} mục trùng lặp</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Độ đồng nhất (ARI)</div>
        <div class="kpi-value kpi-value-accent" style="--valcolor:#60A5FA;">{ari_val:.3f}</div>
        <div class="kpi-foot">{html.escape(ari_delta)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Chính xác / Bao phủ</div>
        <div class="kpi-value">{prec_val:.0f}% <span style="font-size:15px;font-weight:600;color:#9CA3AF;">/ {rec_val:.0f}%</span></div>
        <div class="kpi-foot">Precision / Incident Recall</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 5 Tabs Chính — Sạch sẽ, dễ theo dõi
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Tổng quan & Topology",
    "2. Phân cụm Hybrid",
    "3. Sự cố & Phân tích LLM",
    "4. Đối chứng & Fine-Tune",
    "5. Kiến trúc & Rubric",
])


# =============================================================================
# TAB 1: Tổng quan & Topology
# =============================================================================
with tab1:
    components.html(render_topology_html(df), height=505, scrolling=False)

    col_t1, col_t2 = st.columns([2.25, 1])
    with col_t1:
        df_plot = df.copy()
        df_plot["display_time"] = pd.to_datetime(df_plot["timestamp"], utc=True, errors="coerce")
        df_plot["sev_norm"] = df_plot["severity"].astype(str).str.lower()
        sev_order = {"info": 0, "warning": 1, "critical": 2}
        df_plot["_sev_ord"] = df_plot["sev_norm"].map(sev_order).fillna(0)

        is_multi_round = "round" in df_plot.columns and df_plot["round"].nunique() > 1
        if is_multi_round:
            rounds_sorted = sorted(df_plot["round"].unique())
            slot_step = 420.0
            x_vals = pd.Series(index=df_plot.index, dtype=float)
            tick_vals, tick_texts = [], []
            for r_i, r_name in enumerate(rounds_sorted):
                mask_r = df_plot["round"] == r_name
                ts_r = df_plot.loc[mask_r, "display_time"]
                t0 = ts_r.min()
                rel_s = (ts_r - t0).dt.total_seconds().fillna(0.0)
                max_s = max(float(rel_s.max()), 1.0)
                # Chuẩn hóa mỗi vòng vào khung [0..360] để trải đều toàn bộ 392 chấm, không bị khoảng trống nhiều ngày
                x_vals.loc[mask_r] = r_i * slot_step + (rel_s / max_s) * 350.0
                tick_vals.append(r_i * slot_step + 175.0)
                tick_texts.append(f"Vòng {r_i + 1}")
            df_plot["timeline_x"] = x_vals
            df_plot = df_plot.sort_values("_sev_ord")

            fig_timeline = px.scatter(
                df_plot,
                x="timeline_x",
                y="instance",
                color="sev_norm",
                category_orders={"sev_norm": ["info", "warning", "critical"]},
                hover_data=["round", "timestamp", "alert_name", "description"],
                color_discrete_map={"critical": "#EF4444", "warning": "#F59E0B", "info": "#3B82F6"},
                title=f"Dòng thời gian Alert Storm qua {len(rounds_sorted)} vòng Docker Lab ({len(df_plot)} cảnh báo)",
            )
            fig_timeline.update_traces(marker=dict(size=8.5, opacity=0.88, line=dict(width=0.8, color="#0B101B")))
            for r_i in range(1, len(rounds_sorted)):
                fig_timeline.add_vline(x=r_i * slot_step - 35.0, line_dash="dot", line_color="#334155", line_width=1)
            fig_timeline.update_layout(
                xaxis=dict(title="Tiến trình thu thập theo từng vòng độc lập", tickmode="array", tickvals=tick_vals, ticktext=tick_texts),
                yaxis_title="Thiết bị",
            )
        else:
            df_plot = df_plot.sort_values("_sev_ord")
            fig_timeline = px.scatter(
                df_plot,
                x="display_time",
                y="instance",
                color="sev_norm",
                category_orders={"sev_norm": ["info", "warning", "critical"]},
                hover_data=["alert_name", "description"],
                color_discrete_map={"critical": "#EF4444", "warning": "#F59E0B", "info": "#3B82F6"},
                title="Dòng thời gian phát sinh cảnh báo theo thiết bị (Alert Storm)",
            )
            fig_timeline.update_traces(marker=dict(size=9.5, opacity=0.9, line=dict(width=0.8, color="#0B101B")))
            fig_timeline.update_layout(xaxis_title="Thời gian (UTC)", yaxis_title="Thiết bị")
        render_chart(fig_timeline, height=370)

    with col_t2:
        sev_counts = df["severity"].str.lower().value_counts().reset_index()
        sev_counts.columns = ["Severity", "Count"]
        fig_donut = px.pie(
            sev_counts,
            values="Count",
            names="Severity",
            hole=0.60,
            color="Severity",
            color_discrete_map={"critical": "#EF4444", "warning": "#F59E0B", "info": "#3B82F6"},
            title="Phân bố mức độ cảnh báo",
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        render_chart(fig_donut, height=370)

    with st.expander(f"Tra cứu danh sách cảnh báo chi tiết ({len(df)} bản ghi)", expanded=False):
        c_s1, c_s2 = st.columns([2.5, 1])
        with c_s1:
            q = st.text_input("Tìm theo thiết bị, tên cảnh báo hoặc mô tả:", "", label_visibility="collapsed", placeholder="Lọc theo thiết bị, tên cảnh báo, mô tả...")
        with c_s2:
            sev_opt = st.multiselect("Mức độ:", ["critical", "warning", "info"], default=["critical", "warning", "info"], label_visibility="collapsed")
        view_df = df[["timestamp", "alert_name", "severity", "instance", "description", "ground_truth_incident_id"]].copy()
        if sev_opt:
            view_df = view_df[view_df["severity"].str.lower().isin(sev_opt)]
        if q.strip():
            mask = (
                view_df["instance"].astype(str).str.contains(q, case=False, na=False)
                | view_df["alert_name"].astype(str).str.contains(q, case=False, na=False)
                | view_df["description"].astype(str).str.contains(q, case=False, na=False)
            )
            view_df = view_df[mask]
        st.dataframe(view_df, width="stretch", height=280, hide_index=True)


# =============================================================================
# TAB 2: Phân cụm Hybrid
# =============================================================================
with tab2:
    col_c1, col_c2 = st.columns([1.85, 1])
    with col_c1:
        pred_labels = proposed_res.get("predicted_labels", [])
        if embeddings_2d is not None and len(embeddings_2d) == len(df) and len(pred_labels) == len(df):
            plot_df = df.copy()
            plot_df["PCA-1"] = embeddings_2d[:, 0]
            plot_df["PCA-2"] = embeddings_2d[:, 1]
            plot_df["Cluster"] = [
                f"Cụm {lbl}" if lbl != -1 else "Nhiễu (-1)"
                for lbl in pred_labels
            ]
            fig_pca = px.scatter(
                plot_df,
                x="PCA-1",
                y="PCA-2",
                color="Cluster",
                symbol="severity",
                hover_data=["alert_name", "instance", "ground_truth_incident_id"],
                title="Chiếu không gian vector ngữ nghĩa về 2D (PCA)",
            )
            fig_pca.update_traces(marker=dict(size=9.5, opacity=0.9))
            render_chart(fig_pca, height=390, show_legend=(len(set(pred_labels)) <= 12))
        else:
            st.info("Chạy chế độ trực tiếp để hiển thị biểu đồ chiếu không gian vector 2D.")

    with col_c2:
        c_map = proposed_res["clusters_map"]
        c_sizes = sorted(
            [(str(cid) if "·" in str(cid) else f"Cụm {cid}", len(idxs)) for cid, idxs in c_map.items() if cid != "-1"],
            key=lambda x: x[1],
            reverse=True,
        )
        if c_sizes:
            total_c = len(c_sizes)
            top_sizes = c_sizes[:15]
            bar_title = f"Top 15 cụm lớn nhất (trong {total_c} cụm)" if total_c > 15 else "Quy mô từng cụm sự cố"
            size_df = pd.DataFrame(top_sizes, columns=["Cụm", "Số cảnh báo"])
            fig_sz = px.bar(
                size_df,
                x="Số cảnh báo",
                y="Cụm",
                orientation="h",
                color_discrete_sequence=["#3B82F6"],
                text="Số cảnh báo",
                title=bar_title,
            )
            fig_sz.update_traces(textposition="outside")
            fig_sz.update_layout(yaxis=dict(autorange="reversed"))
            render_chart(fig_sz, height=390, show_legend=False)

    valid_clusters = sorted(
        [(cid, [i for i in idxs if 0 <= i < len(df)]) for cid, idxs in proposed_res["clusters_map"].items() if cid != "-1"],
        key=lambda x: len(x[1]),
        reverse=True,
    )
    valid_clusters = [(cid, idxs) for cid, idxs in valid_clusters if idxs]
    if valid_clusters:
        section_header("Kiểm tra cảnh báo thành viên theo cụm", "Chọn một cụm để xem danh sách alert được gom vào cùng nhau")
        cl_options = [
            f"Cụm {cid} — {len(idxs)} alerts · {df.iloc[idxs]['instance'].nunique()} thiết bị"
            for cid, idxs in valid_clusters
        ]
        sel_idx = st.selectbox("Chọn cụm:", range(len(cl_options)), format_func=lambda i: cl_options[i], label_visibility="collapsed")
        sel_cid, sel_indices = valid_clusters[sel_idx]
        sub_df = df.iloc[sel_indices]
        st.dataframe(
            sub_df[["timestamp", "alert_name", "severity", "instance", "description"]],
            width="stretch",
            height=260,
            hide_index=True,
        )


# =============================================================================
# TAB 3: Sự cố & Phân tích LLM (Master-Detail NOC Triage)
# =============================================================================
with tab3:
    incidents = proposed_res.get("incidents", [])
    if not incidents:
        st.warning("Chưa có kết quả phân tích LLM.")
    else:
        col_f1, col_f2, col_f3 = st.columns([1.8, 1.3, 1])
        with col_f1:
            prio_filter = st.multiselect(
                "Lọc theo mức ưu tiên",
                options=["P1", "P2", "P3", "P4"],
                default=["P1", "P2", "P3", "P4"],
            )
        with col_f2:
            view_mode = st.radio(
                "Chế độ xem",
                options=["Bảng + Chi tiết", "Tất cả thẻ"],
                horizontal=True,
            )
        with col_f3:
            filtered_inc = [
                (i, inc) for i, inc in enumerate(incidents, 1)
                if str(inc.get("priority", "P3")).upper() in prio_filter
            ]
            p1_cnt = sum(1 for _, x in filtered_inc if str(x.get("priority", "")).upper() == "P1")
            st.markdown(
                f"<div style='padding-top:26px;text-align:right;color:#9CA3AF;font-size:13px;'>"
                f"Hiển thị <b style='color:#F9FAFB;'>{len(filtered_inc)}/{len(incidents)}</b> sự cố · "
                f"<b style='color:#EF4444;'>{p1_cnt} P1 Khẩn cấp</b>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if not filtered_inc:
            st.info("Không có sự cố nào khớp bộ lọc mức ưu tiên.")
        elif view_mode == "Bảng + Chi tiết":
            # Bảng tổng quan giúp quét nhanh toàn bộ sự cố trong 3 giây
            queue_rows = []
            for idx, inc in filtered_inc:
                conf_v = float(inc.get("confidence_score") or 0.0)
                conf_str = f"{conf_v * 100:.0f}%" if conf_v <= 1.0 else f"{conf_v:.0f}%"
                svcs = ", ".join(str(s) for s in (inc.get("affected_services") or [])[:4])
                rc_short = str(inc.get("root_cause", ""))
                if len(rc_short) > 105:
                    rc_short = rc_short[:102] + "..."
                queue_rows.append({
                    "#": idx,
                    "Cụm": inc.get("cluster_id", ""),
                    "Ưu tiên": str(inc.get("priority", "P3")).upper(),
                    "Tin cậy": conf_str,
                    "Thiết bị ảnh hưởng": svcs,
                    "Nguyên nhân gốc (Tóm gọn)": rc_short,
                })
            st.dataframe(pd.DataFrame(queue_rows), width="stretch", hide_index=True, height=min(280, 44 + 36 * len(queue_rows)))

            section_header("Chi tiết sự cố đang chọn", "Chọn một sự cố trong hàng đợi để xem nguyên nhân gốc & bước khắc phục")
            inc_labels = [
                f"Sự cố #{idx} · [{str(inc.get('priority', 'P3')).upper()}] {inc.get('cluster_id', '')} — {str(inc.get('root_cause', ''))[:80]}"
                for idx, inc in filtered_inc
            ]
            chosen_pos = st.selectbox("Chọn sự cố:", range(len(inc_labels)), format_func=lambda i: inc_labels[i], label_visibility="collapsed")
            chosen_idx, chosen_inc = filtered_inc[chosen_pos]
            render_incident_card(chosen_idx, chosen_inc, show_cot=True)
        else:
            for idx, inc in filtered_inc:
                render_incident_card(idx, inc, show_cot=True)

        triage = proposed_res.get("triage_report")
        if triage and triage.get("overall_situation_summary"):
            with st.expander("Báo cáo Bàn giao Ca trực NOC (Shift Handoff)", expanded=False):
                obs_text = str(triage.get("cross_incident_observations") or "").strip()
                staff_plan = triage.get("staff_allocation_plan") or {}
                staff_text = str(staff_plan.get("summary") or "").strip() if isinstance(staff_plan, dict) else ""
                right_html = ""
                if obs_text or staff_text:
                    right_html = (
                        '<div class="handoff-box">'
                        + (f'<div class="field-lbl" style="color:#93C5FD;">Tương quan liên sự cố</div><div style="margin-bottom:10px;">{html.escape(obs_text)}</div>' if obs_text else "")
                        + (f'<div class="field-lbl" style="color:#93C5FD;">Phân công kỹ sư trực</div><div>{html.escape(staff_text)}</div>' if staff_text else "")
                        + "</div>"
                    )
                st.markdown(
                    f"""
                    <div class="handoff-grid">
                      <div class="handoff-box">
                        <div class="field-lbl" style="color:#93C5FD;">Toàn cảnh hệ thống</div>
                        <div>{html.escape(str(triage.get("overall_situation_summary", "")))}</div>
                      </div>
                      {right_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# =============================================================================
# TAB 4: Đối chứng & Fine-Tune (4 Sub-views gọn gàng, không cuộn dài)
# =============================================================================
with tab4:
    real_runs_data = load_json_if_exists(str(RESULTS_DIR / "real_runs_summary.json"))
    stability_data = load_json_if_exists(str(RESULTS_DIR / "stability_report.json"))
    ft_v2_data = load_json_if_exists(str(RESULTS_DIR / "finetune_v2_results_fixed.json"))
    ft_data = load_json_if_exists(str(RESULTS_DIR / "finetune_comparison.json"))

    eval_views = ["Phiên hiện tại"]
    if real_runs_data and "systems" in real_runs_data:
        eval_views.append("Docker Lab thật (6 vòng)")
    if stability_data and "results" in stability_data:
        eval_views.append("Độ ổn định & Ablation (5 lần)")
    if (ft_v2_data and "real_docker_holdout_18" in ft_v2_data) or (ft_data and "base_model" in ft_data and "finetuned_model" in ft_data):
        eval_views.append("Fine-Tune QLoRA 4-bit")

    selected_eval = st.radio(
        "Chọn nhóm kết quả thực nghiệm:",
        options=eval_views,
        horizontal=True,
        label_visibility="collapsed",
    )

    # --- VIEW 1: Phiên hiện tại ---
    if selected_eval == "Phiên hiện tại":
        section_header("Đối chứng 3 hệ thống trên dữ liệu đang hiển thị", "Rule-Based vs TF-IDF + ML vs Proposed (Hybrid + LLM)")
        metrics_names = ["Reduction (%)", "Recall", "Precision", "Purity", "ARI", "NMI"]
        v_rule = [
            m_rule.get("alert_reduction_rate", 0),
            m_rule.get("incident_recall", 0) * 100,
            m_rule.get("incident_precision", 0) * 100,
            m_rule.get("clustering_purity", 0) * 100,
            max(0.0, m_rule.get("adjusted_rand_index", 0) * 100),
            m_rule.get("normalized_mutual_info", 0) * 100,
        ]
        v_tfidf = [
            m_tfidf.get("alert_reduction_rate", 0),
            m_tfidf.get("incident_recall", 0) * 100,
            m_tfidf.get("incident_precision", 0) * 100,
            m_tfidf.get("clustering_purity", 0) * 100,
            max(0.0, m_tfidf.get("adjusted_rand_index", 0) * 100),
            m_tfidf.get("normalized_mutual_info", 0) * 100,
        ]
        v_prop = [
            m_prop.get("alert_reduction_rate", 0),
            m_prop.get("incident_recall", 0) * 100,
            m_prop.get("incident_precision", 0) * 100,
            m_prop.get("clustering_purity", 0) * 100,
            max(0.0, m_prop.get("adjusted_rand_index", 0) * 100),
            m_prop.get("normalized_mutual_info", 0) * 100,
        ]

        col_e1, col_e2 = st.columns([1.45, 1])
        with col_e1:
            fig_bar = go.Figure(data=[
                go.Bar(name="Rule-Based", x=metrics_names, y=v_rule, marker_color="#4B5563"),
                go.Bar(name="TF-IDF + ML", x=metrics_names, y=v_tfidf, marker_color="#3B82F6"),
                go.Bar(name="Proposed (Hybrid + LLM)", x=metrics_names, y=v_prop, marker_color="#10B981"),
            ])
            fig_bar.update_layout(barmode="group", title="So sánh hiệu năng (Thang 0–100%)", yaxis_title="Điểm (%)", yaxis_range=[0, 108])
            render_chart(fig_bar, height=370)

        with col_e2:
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(r=v_rule + [v_rule[0]], theta=metrics_names + [metrics_names[0]], fill="toself", name="Rule-Based", line_color="#6B7280"))
            fig_radar.add_trace(go.Scatterpolar(r=v_tfidf + [v_tfidf[0]], theta=metrics_names + [metrics_names[0]], fill="toself", name="TF-IDF", line_color="#3B82F6"))
            fig_radar.add_trace(go.Scatterpolar(r=v_prop + [v_prop[0]], theta=metrics_names + [metrics_names[0]], fill="toself", name="Proposed", line_color="#10B981"))
            fig_radar.update_layout(
                polar=dict(bgcolor="#0D1320", radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1F2937")),
                title="Biểu đồ Radar đa tiêu chí",
            )
            render_chart(fig_radar, height=370)

        comp_rows = report.get("comparison_summary", {}).get("metrics_table", [])
        if comp_rows:
            comp_df = pd.DataFrame(comp_rows)
            comp_df.columns = ["Chỉ số đánh giá", "Baseline 1 (Rule-Based)", "Baseline 2 (TF-IDF + ML)", "Proposed (Hybrid + LLM)"]
            st.dataframe(comp_df, width="stretch", hide_index=True)

    # --- VIEW 2: Docker Lab Thật (6 vòng · 392 alerts) ---
    elif selected_eval == "Docker Lab thật (6 vòng)" and real_runs_data:
        rounds_list = real_runs_data.get("rounds", [])
        sys_prop = real_runs_data["systems"]["proposed_system"]
        sys_rule = real_runs_data["systems"]["baseline_rulebased"]
        sys_tfidf = real_runs_data["systems"]["baseline_tfidf"]

        section_header(
            f"Thực nghiệm lặp trên Docker Lab thật ({len(rounds_list)} vòng độc lập)",
            "392 cảnh báo thật từ Prometheus & Alertmanager · 35 sự cố gieo thật · xáo trộn thứ tự mỗi vòng",
        )
        st.markdown(
            f"""
            <div class="kpi-grid-4">
              <div class="kpi-card">
                <div class="kpi-label">ARI Trung bình</div>
                <div class="kpi-value kpi-value-accent" style="--valcolor:#10B981;">{sys_prop['adjusted_rand_index']['mean']:.3f}</div>
                <div class="kpi-foot">± {sys_prop['adjusted_rand_index']['std']:.3f} · gấp {sys_prop['adjusted_rand_index']['mean']/max(sys_rule['adjusted_rand_index']['mean'], 1e-6):.1f}× Rule-Based</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">NMI Trung bình</div>
                <div class="kpi-value kpi-value-accent" style="--valcolor:#60A5FA;">{sys_prop['normalized_mutual_info']['mean']:.3f}</div>
                <div class="kpi-foot">± {sys_prop['normalized_mutual_info']['std']:.3f} · Rule-Based: {sys_rule['normalized_mutual_info']['mean']:.3f}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Độ thuần khiết (Purity)</div>
                <div class="kpi-value">{sys_prop['clustering_purity']['mean']*100:.1f}%</div>
                <div class="kpi-foot">Precision: {sys_prop['incident_precision']['mean']*100:.0f}% · Không báo động giả</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Giảm tải trung bình</div>
                <div class="kpi-value">{sys_prop['alert_reduction_rate']['mean']:.1f}%</div>
                <div class="kpi-foot">392 cảnh báo → 54 cụm sự cố</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_r1, col_r2 = st.columns([1.3, 1.2])
        with col_r1:
            fig_rounds = go.Figure()
            fig_rounds.add_trace(go.Scatter(
                x=rounds_list, y=sys_prop["adjusted_rand_index"]["values"],
                mode="lines+markers", name="Proposed (Adaptive τ)", line=dict(color="#10B981", width=3), marker=dict(size=8),
            ))
            fig_rounds.add_trace(go.Scatter(
                x=rounds_list, y=sys_rule["adjusted_rand_index"]["values"],
                mode="lines+markers", name="Rule-Based", line=dict(color="#9CA3AF", width=2, dash="dash"),
            ))
            fig_rounds.add_trace(go.Scatter(
                x=rounds_list, y=sys_tfidf["adjusted_rand_index"]["values"],
                mode="lines+markers", name="TF-IDF + DBSCAN", line=dict(color="#3B82F6", width=2, dash="dot"),
            ))
            fig_rounds.update_layout(title="Biến thiên chỉ số ARI qua 6 vòng Docker Lab độc lập", yaxis_title="ARI", yaxis_range=[-0.1, 0.85])
            render_chart(fig_rounds, height=360)

        with col_r2:
            rr_labels = {
                "baseline_rulebased": "Baseline 1 (Rule-Based)",
                "baseline_tfidf": "Baseline 2 (TF-IDF + DBSCAN)",
                "proposed_system": "Proposed (Adaptive τ + Groq)",
            }
            rr_rows = []
            for s_key, s_label in rr_labels.items():
                sd = real_runs_data["systems"].get(s_key, {})
                if sd:
                    rr_rows.append({
                        "Phương pháp": s_label,
                        "Reduction (%)": f"{sd['alert_reduction_rate']['mean']:.2f} ± {sd['alert_reduction_rate']['std']:.2f}",
                        "Recall": f"{sd['incident_recall']['mean']:.3f}",
                        "Precision": f"{sd['incident_precision']['mean']:.3f}",
                        "Purity": f"{sd['clustering_purity']['mean']:.3f}",
                        "ARI": f"{sd['adjusted_rand_index']['mean']:.3f} ± {sd['adjusted_rand_index']['std']:.3f}",
                        "NMI": f"{sd['normalized_mutual_info']['mean']:.3f}",
                    })
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(rr_rows), width="stretch", hide_index=True)
            st.caption("Lưu ý: Recall của Proposed đạt 100% (29/29) trên toàn bộ sự cố đa cảnh báo; 6 sự cố network_latency chỉ sinh 1 alert đơn lẻ nhỏ hơn min_cluster_size=4.")

    # --- VIEW 3: Độ ổn định & Ablation (5 lần) ---
    elif selected_eval == "Độ ổn định & Ablation (5 lần)" and stability_data:
        section_header(
            f"Kiểm chứng độ ổn định ({stability_data.get('n_runs', 5)} lần lặp) & Ablation Study",
            "Chứng minh vai trò bắt buộc của trọng số thời gian (α=0.40 so với Pure Semantic α=1.0)",
        )
        s_rows = []
        ab_names, ab_ari, ab_nmi = [], [], []
        for s_name, st_dict in stability_data["results"].items():
            s_rows.append({
                "Phương pháp": s_name,
                "Reduction (%)": f"{st_dict['alert_reduction_rate']['mean']:.2f} ± {st_dict['alert_reduction_rate']['std']:.2f}",
                "Recall": f"{st_dict['incident_recall']['mean']:.3f} ± {st_dict['incident_recall']['std']:.3f}",
                "Precision": f"{st_dict['incident_precision']['mean']:.3f} ± {st_dict['incident_precision']['std']:.3f}",
                "ARI": f"{st_dict['adjusted_rand_index']['mean']:.3f} ± {st_dict['adjusted_rand_index']['std']:.3f}",
                "NMI": f"{st_dict['normalized_mutual_info']['mean']:.3f} ± {st_dict['normalized_mutual_info']['std']:.3f}",
            })
            ab_names.append(s_name)
            ab_ari.append(st_dict["adjusted_rand_index"]["mean"])
            ab_nmi.append(st_dict["normalized_mutual_info"]["mean"])

        fig_ab = go.Figure(data=[
            go.Bar(name="ARI (Mean)", x=ab_names, y=ab_ari, marker_color="#10B981", text=[f"{v:.3f}" for v in ab_ari], textposition="outside"),
            go.Bar(name="NMI (Mean)", x=ab_names, y=ab_nmi, marker_color="#3B82F6", text=[f"{v:.3f}" for v in ab_nmi], textposition="outside"),
        ])
        fig_ab.update_layout(barmode="group", title="So sánh ARI & NMI (Ablation: Bỏ yếu tố thời gian khiến ARI tụt từ 0.715 → 0.194)", yaxis_range=[0, 1.0])
        render_chart(fig_ab, height=360)
        st.dataframe(pd.DataFrame(s_rows), width="stretch", hide_index=True)

    # --- VIEW 4: Fine-Tune QLoRA 4-bit (Ưu tiên v2 In-Domain + Unseen Multi-Topology) ---
    elif selected_eval == "Fine-Tune QLoRA 4-bit" and ft_v2_data and "real_docker_holdout_18" in ft_v2_data:
        bm = ft_v2_data["real_docker_holdout_18"]["base_qwen25_3b"]
        fm = ft_v2_data["real_docker_holdout_18"]["qlora_v2_qwen25_3b"]
        gm = ft_v2_data["real_docker_holdout_18"]["groq_120b_ref_r5"]
        un_b = ft_v2_data["unseen_multi_topology_60"]["base_qwen25_3b"]
        un_f = ft_v2_data["unseen_multi_topology_60"]["qlora_v2_qwen25_3b"]

        section_header(
            "Fine-Tuning LLM Cục bộ bằng QLoRA 4-bit v2 (0% LLM tạo data)",
            "Qwen/Qwen2.5-3B-Instruct · LoRA r=16, alpha=32 (0.96% tham số) · 871 train / 118 val / 18 cụm thật Hold-out (Vòng 5–6)",
        )
        st.markdown(
            f"""
            <div class="kpi-grid-4">
              <div class="kpi-card">
                <div class="kpi-label">Root Cause Host (18 cụm thật)</div>
                <div class="kpi-value kpi-value-accent" style="--valcolor:#10B981;">{fm['root_cause_host_accuracy']:.1f}%</div>
                <div class="kpi-foot">Base: {bm['root_cause_host_accuracy']:.1f}% · Groq 120B: {gm['root_cause_host_accuracy_r5']:.1f}%</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Priority P1–P4 (18 cụm thật)</div>
                <div class="kpi-value kpi-value-accent" style="--valcolor:#10B981;">{fm['priority_accuracy']:.1f}%</div>
                <div class="kpi-foot">Valid JSON: {fm['valid_json_rate']:.0f}% · Actionability: {fm['actionability_score']:.3f}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Unseen Multi-Topo (60 mẫu mới)</div>
                <div class="kpi-value kpi-value-accent" style="--valcolor:#60A5FA;">{un_f['root_cause_host_accuracy']:.1f}%</div>
                <div class="kpi-foot">Base: {un_b['root_cause_host_accuracy']:.1f}% (+{un_f['root_cause_host_accuracy'] - un_b['root_cause_host_accuracy']:.1f}%) · Ảo giác IP: {un_f['ip_hallucination_rate']:.1f}%</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Hội tụ Huấn luyện (2 Epochs)</div>
                <div class="kpi-value">0.1485</div>
                <div class="kpi-foot">Val Loss (218 steps) · Token Acc: 95.30%</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_ft1, col_ft2 = st.columns(2)
        with col_ft1:
            ft_labels = ["Root Cause Host (%)", "Priority Acc (%)", "Actionability (×100)", "Unseen Topo Host (%)"]
            fig_ft = go.Figure(data=[
                go.Bar(
                    name="Base Qwen2.5-3B",
                    x=ft_labels,
                    y=[bm["root_cause_host_accuracy"], bm["priority_accuracy"], bm["actionability_score"] * 100, un_b["root_cause_host_accuracy"]],
                    marker_color="#64748B",
                    text=[f"{bm['root_cause_host_accuracy']:.1f}%", f"{bm['priority_accuracy']:.1f}%", f"{bm['actionability_score']*100:.1f}", f"{un_b['root_cause_host_accuracy']:.1f}%"],
                    textposition="outside",
                ),
                go.Bar(
                    name="Groq 120B (Cloud Ref)",
                    x=ft_labels[:3],
                    y=[gm["root_cause_host_accuracy_r5"], gm["priority_accuracy_r5"], gm["actionability_score"] * 100],
                    marker_color="#3B82F6",
                    text=[f"{gm['root_cause_host_accuracy_r5']:.1f}%", f"{gm['priority_accuracy_r5']:.1f}%", f"{gm['actionability_score']*100:.1f}"],
                    textposition="outside",
                ),
                go.Bar(
                    name="QLoRA v2 (3B On-Prem)",
                    x=ft_labels,
                    y=[fm["root_cause_host_accuracy"], fm["priority_accuracy"], fm["actionability_score"] * 100, un_f["root_cause_host_accuracy"]],
                    marker_color="#10B981",
                    text=[f"{fm['root_cause_host_accuracy']:.1f}%", f"{fm['priority_accuracy']:.1f}%", f"{fm['actionability_score']*100:.1f}", f"{un_f['root_cause_host_accuracy']:.1f}%"],
                    textposition="outside",
                ),
            ])
            fig_ft.update_layout(barmode="group", title="Đối chứng 3 Mô hình (18 cụm thật Hold-out & 60 mẫu Topo mới)", yaxis_range=[0, 118])
            render_chart(fig_ft, height=370)

        with col_ft2:
            logs = ft_v2_data.get("train_log_history", [])
            tr_steps = [e["step"] for e in logs if "loss" in e]
            tr_loss = [e["loss"] for e in logs if "loss" in e]
            ev_steps = [e["step"] for e in logs if "eval_loss" in e]
            ev_loss = [e["eval_loss"] for e in logs if "eval_loss" in e]
            if tr_steps:
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(x=tr_steps, y=tr_loss, mode="lines+markers", name="Training Loss (871 mẫu)", line=dict(color="#3B82F6", width=2.5)))
                if ev_steps:
                    fig_loss.add_trace(go.Scatter(x=ev_steps, y=ev_loss, mode="lines+markers", name="Val Loss (118 Unseen Topo)", line=dict(color="#10B981", width=3), marker=dict(size=9)))
                fig_loss.update_layout(title="Hội tụ Loss QLoRA v2 qua 218 Steps / 2 Epochs (Token Acc: 95.30%)", xaxis_title="Training Step", yaxis_title="Cross-Entropy Loss")
                render_chart(fig_loss, height=370)

    # Fallback: Fine-Tune QLoRA v1 (nếu chỉ có finetune_comparison.json)
    elif selected_eval == "Fine-Tune QLoRA 4-bit" and ft_data:
        b_m = ft_data["base_model"]
        f_m = ft_data["finetuned_model"]
        section_header(
            "Fine-Tuning LLM Thực tế bằng QLoRA 4-bit",
            "Qwen/Qwen2.5-3B-Instruct · LoRA r=16, alpha=32 (0.96% tham số) · 396 train / 99 val · Colab GPU T4",
        )
        st.markdown(
            f"""
            <div class="kpi-grid-3">
              <div class="kpi-card">
                <div class="kpi-label">Valid JSON Rate</div>
                <div class="kpi-value kpi-value-accent" style="--valcolor:#10B981;">{f_m['valid_json_rate']:.1f}%</div>
                <div class="kpi-foot">Từ {b_m['valid_json_rate']:.1f}% (+{f_m['valid_json_rate'] - b_m['valid_json_rate']:.1f}%)</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Root Cause Host Accuracy</div>
                <div class="kpi-value kpi-value-accent" style="--valcolor:#10B981;">{f_m['root_cause_host_accuracy']:.1f}%</div>
                <div class="kpi-foot">Từ {b_m['root_cause_host_accuracy']:.1f}% (+{f_m['root_cause_host_accuracy'] - b_m['root_cause_host_accuracy']:.1f}%)</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Priority Accuracy</div>
                <div class="kpi-value kpi-value-accent" style="--valcolor:#60A5FA;">{f_m['priority_accuracy']:.1f}%</div>
                <div class="kpi-foot">Từ {b_m['priority_accuracy']:.1f}% (+{f_m['priority_accuracy'] - b_m['priority_accuracy']:.1f}%) · 40 mẫu Val</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_ft1, col_ft2 = st.columns(2)
        with col_ft1:
            ft_labels = ["Valid JSON (%)", "Priority Acc (%)", "Root Cause Host (%)"]
            fig_ft = go.Figure(data=[
                go.Bar(name="Base Qwen2.5-3B", x=ft_labels, y=[b_m["valid_json_rate"], b_m["priority_accuracy"], b_m["root_cause_host_accuracy"]], marker_color="#4B5563", text=[f"{b_m['valid_json_rate']:.1f}%", f"{b_m['priority_accuracy']:.1f}%", f"{b_m['root_cause_host_accuracy']:.1f}%"], textposition="outside"),
                go.Bar(name="Fine-Tuned QLoRA", x=ft_labels, y=[f_m["valid_json_rate"], f_m["priority_accuracy"], f_m["root_cause_host_accuracy"]], marker_color="#10B981", text=[f"{f_m['valid_json_rate']:.1f}%", f"{f_m['priority_accuracy']:.1f}%", f"{f_m['root_cause_host_accuracy']:.1f}%"], textposition="outside"),
            ])
            fig_ft.update_layout(barmode="group", title="Base Model vs Fine-Tuned QLoRA (do_sample=False)", yaxis_range=[0, 115])
            render_chart(fig_ft, height=360)

        with col_ft2:
            epochs = ft_data.get("epochs", [])
            if epochs:
                ep_df = pd.DataFrame(epochs)
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(x=ep_df["epoch"], y=ep_df["training_loss"], mode="lines+markers", name="Training Loss", line=dict(color="#3B82F6", width=3)))
                fig_loss.add_trace(go.Scatter(x=ep_df["epoch"], y=ep_df["validation_loss"], mode="lines+markers", name="Validation Loss", line=dict(color="#10B981", width=3)))
                fig_loss.update_layout(title="Hội tụ Loss qua 3 Epochs (Token Acc: 93.05%)", xaxis_title="Epoch", yaxis_title="Loss", xaxis=dict(dtick=1))
                render_chart(fig_loss, height=360)


# =============================================================================
# TAB 5: Kiến trúc, Đối chiếu SOTA & Rubric
# =============================================================================
with tab5:
    section_header("Kiến trúc Pipeline AIOps 3 Tầng", "Tự động hóa trọn quy trình từ Prometheus/Alertmanager đến thẻ sự cố NOC")
    st.markdown(
        """
        <div class="pipe-grid">
          <div class="pipe-card" style="--accent:#3B82F6;">
            <div class="pipe-step">Tầng 1 · Tiền xử lý & Đặc trưng</div>
            <div class="pipe-name">Embedding + Adaptive Temporal Decay</div>
            <ul class="pipe-list">
              <li>Làm sạch chuỗi & ẩn danh IPv4 → <code>IP_ADDR</code></li>
              <li>Sentence Embedding <code>all-MiniLM-L6-v2</code> (384 chiều)</li>
              <li>Khoảng cách thời gian tự thích nghi <code>τ ∈ [30s, 300s]</code></li>
            </ul>
          </div>
          <div class="pipe-card" style="--accent:#10B981;">
            <div class="pipe-step">Tầng 2 · Phân cụm không giám sát</div>
            <div class="pipe-name">Hybrid Distance + Temporal HDBSCAN</div>
            <ul class="pipe-list">
              <li>Kết hợp <code>D = 0.40·D_sem + 0.60·D_time</code></li>
              <li>HDBSCAN không cần biết trước số sự cố K</li>
              <li>Tự lọc nhiễu & gán lại điểm cận cụm (<code>&lt; 0.55</code>)</li>
            </ul>
          </div>
          <div class="pipe-card" style="--accent:#F59E0B;">
            <div class="pipe-step">Tầng 3 · Suy luận & Tóm tắt</div>
            <div class="pipe-name">LLM Reasoning + QLoRA On-Premise</div>
            <ul class="pipe-list">
              <li>Chain-of-Thought + Guardrails chống ảo giác (0%)</li>
              <li>JSON tiếng Việt chuẩn, tự retry khi lỗi cú pháp / 429</li>
              <li>Hỗ trợ Groq / Gemini / Ollama & Qwen2.5-3B QLoRA</li>
            </ul>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header("Đối chiếu với các công trình & hệ thống thực tế (SOTA)")
    sota_df = pd.DataFrame([
        {
            "Hệ thống / Công trình": "Prometheus Alertmanager",
            "Gom nhóm cảnh báo": "Luật tĩnh theo nhãn (group_by)",
            "Suy luận Root Cause": "Không có (kỹ sư tự đọc)",
            "Điểm vượt trội của B3": "Gom cascade đa thiết bị, ARI gấp 9.5× trên lab thật",
        },
        {
            "Hệ thống / Công trình": "AlertStorm / iPACK",
            "Gom nhóm cảnh báo": "TF-IDF / Log Template + cửa sổ tĩnh",
            "Suy luận Root Cause": "Heuristic / cây quyết định tĩnh",
            "Điểm vượt trội của B3": "Dense Embedding + Adaptive τ + LLM giải thích tiếng Việt",
        },
        {
            "Hệ thống / Công trình": "RCACopilot (Microsoft, EuroSys 2024)",
            "Gom nhóm cảnh báo": "Phân loại có giám sát từ ticket lịch sử",
            "Suy luận Root Cause": "GPT-4 + Few-shot CoT",
            "Điểm vượt trội của B3": "HDBSCAN không cần nhãn lịch sử + QLoRA 3B chạy nội bộ",
        },
        {
            "Hệ thống / Công trình": "Xpert (ICSE 2024)",
            "Gom nhóm cảnh báo": "In-context RAG tìm sự cố quá khứ",
            "Suy luận Root Cause": "LLM sinh truy vấn KQL",
            "Điểm vượt trội của B3": "Triage thời gian thực + Guardrails kiểm chứng ảo giác",
        },
    ])
    st.dataframe(sota_df, width="stretch", hide_index=True)

    section_header("Khung đánh giá Rubric môn học (NT539.R11)")
    rubric_df = pd.DataFrame([
        {"Tiêu chí": "1. Định nghĩa bài toán & động lực", "Tỷ trọng": "15%", "Đáp ứng của nhóm": "Giải quyết Alert Storm & Alert Fatigue trên hạ tầng Docker 13 container thật."},
        {"Tiêu chí": "2. Thiết kế hệ thống / Agent", "Tỷ trọng": "25%", "Đáp ứng của nhóm": "Pipeline 3 tầng: MiniLM + Adaptive Temporal HDBSCAN + LLM Reasoning & QLoRA 4-bit."},
        {"Tiêu chí": "3. Evaluation có số liệu", "Tỷ trọng": "30%", "Đáp ứng của nhóm": "6 vòng Docker Lab thật (392 alerts) + 5-Run Stability + Ablation + Fine-tune + Rubric 2 người chấm."},
        {"Tiêu chí": "4. Thảo luận giới hạn & rủi ro", "Tỷ trọng": "15%", "Đáp ứng của nhóm": "Phân tích sự cố đơn alert (cpu_stress), quota API cloud (fallback), giới hạn Priority trên model 3B."},
        {"Tiêu chí": "5. Trình bày & phản biện", "Tỷ trọng": "15%", "Đáp ứng của nhóm": "Dashboard NOC trực quan 5 tab, Unit Test 3/3 pass, mã nguồn tái lập đầy đủ."},
    ])
    st.dataframe(rubric_df, width="stretch", hide_index=True)
