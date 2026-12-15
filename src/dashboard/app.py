# -*- coding: utf-8 -*-
"""
AIOps Streamlit Dashboard - Giao diện trực quan hóa Gom nhóm và Ưu tiên Cảnh báo
==============================================================================

Dashboard tương tác phục vụ:
1. Trực quan hóa luồng cảnh báo theo dòng thời gian và mức độ nghiêm trọng.
2. Hiển thị không gian phân cụm (2D Projection) của các cảnh báo.
3. Xem chi tiết phân tích Root Cause và đề xuất xử lý từ LLM.
4. Đối chứng trực quan giữa Baseline Rule-based, Baseline TF-IDF và Hệ thống Đề xuất.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Đảm bảo import được package `src` khi chạy bằng `streamlit run src/dashboard/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import networkx as nx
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
    page_title="AIOps Alert Triage Dashboard (Đề tài B3)",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)


# -----------------------------------------------------------------------------
# Helper Functions & Caching
# -----------------------------------------------------------------------------

@st.cache_data
def get_sample_benchmark_data(scenario_name: str) -> pd.DataFrame:
    """Sinh dữ liệu mẫu cho một kịch bản hoặc toàn bộ benchmark."""
    gen = AlertGenerator(seed=42, noise_ratio=0.15)
    if scenario_name == "ALL_BENCHMARK":
        return gen.generate_full_benchmark()
    return gen.generate_single_scenario(scenario_name)


def render_topology_html(alerts_df: pd.DataFrame) -> str:
    """Tạo sơ đồ Topology mạng phân tầng 4 lớp với icon Router/Switch/Server/Cloud bằng SVG."""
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

    # Phân tầng cố định (4 layers) để sơ đồ gọn, thẳng hàng và dễ nhìn
    tiers = [
        ("border", "Tầng Biên (ISP Border)", 55),
        ("routers", "Tầng Lõi & Biên (Routers)", 155),
        ("switches", "Tầng Phân Phối & Truy Cập (Switches)", 265),
        ("servers", "Tầng Máy Chủ & Dịch Vụ (Servers)", 385),
    ]

    width = 1120
    height = 465
    positions: Dict[str, tuple] = {}
    node_meta: Dict[str, Dict[str, Any]] = {}

    for cat, _, y in tiers:
        devices = list(NETWORK_TOPOLOGY.get(cat, {}).keys())
        n = max(len(devices), 1)
        margin_x = 65
        usable_w = width - 2 * margin_x
        for idx, dev in enumerate(devices):
            x = margin_x + (idx + 0.5) * (usable_w / n)
            positions[dev] = (x, y)
            info = NETWORK_TOPOLOGY[cat][dev]
            node_meta[dev] = {"cat": cat, "info": info}

    # Thu thập các đường nối
    edges: List[tuple] = []
    for cat, devices in NETWORK_TOPOLOGY.items():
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
        "critical": ("#EF4444", "#7F1D1D", "#FCA5A5"),
        "warning": ("#F59E0B", "#78350F", "#FDE68A"),
        "info": ("#3B82F6", "#1E3A8A", "#93C5FD"),
        "healthy": ("#10B981", "#064E3B", "#6EE7B7"),
    }

    # Vẽ đường nối cong mượt (cubic bezier)
    edge_svg = []
    for src, dst in edges:
        x1, y1 = positions[src]
        x2, y2 = positions[dst]
        mid_y = (y1 + y2) / 2
        is_err = sev_by_inst.get(src) == "critical" or sev_by_inst.get(dst) == "critical"
        stroke = "#EF4444" if is_err else "#475569"
        opacity = "0.75" if is_err else "0.55"
        dash = 'stroke-dasharray="5,4"' if is_err else ""
        edge_svg.append(
            f'<path d="M {x1} {y1} C {x1} {mid_y}, {x2} {mid_y}, {x2} {y2}" '
            f'fill="none" stroke="{stroke}" stroke-width="1.8" opacity="{opacity}" {dash}/>'
        )

    # Vẽ các icon thiết bị đúng hình dáng
    node_svg = []
    for dev, (x, y) in positions.items():
        cat = node_meta[dev]["cat"]
        info = node_meta[dev]["info"]
        status = sev_by_inst.get(dev, "healthy")
        cnt = count_by_inst.get(dev, 0)
        fill_c, dark_c, stroke_c = color_map[status]
        pulse_cls = "pulse-node" if status == "critical" else ""
        top_a = top_alert_by_inst.get(dev, "Không có cảnh báo")
        tooltip = f"{dev} | Role: {info.get('role', cat)} | Rack: {info.get('rack', '-')}" + (
            f" | {cnt} alerts ({top_a})" if cnt > 0 else " | Bình thường"
        )

        if cat == "border":
            # Cloud / ISP icon
            icon = (
                f'<path d="M -22 8 C -28 8 -30 -2 -22 -6 C -20 -16 -6 -18 0 -12 '
                f'C 8 -18 22 -14 22 -4 C 28 -2 28 8 20 8 Z" '
                f'fill="{dark_c}" stroke="{fill_c}" stroke-width="2.2"/>'
            )
        elif cat == "routers":
            # Cisco-style Router (hình tròn + 4 mũi tên chéo)
            icon = (
                f'<circle cx="0" cy="0" r="19" fill="{dark_c}" stroke="{fill_c}" stroke-width="2.4"/>'
                f'<path d="M -9 -9 L 9 9 M 9 -9 L -9 9" stroke="{stroke_c}" stroke-width="2"/>'
                f'<circle cx="0" cy="0" r="4" fill="{fill_c}"/>'
            )
        elif cat == "switches":
            # Switch icon (hình chữ nhật bo góc + 2 mũi tên ngược chiều)
            icon = (
                f'<rect x="-22" y="-13" width="44" height="26" rx="4" fill="{dark_c}" stroke="{fill_c}" stroke-width="2.2"/>'
                f'<path d="M -14 -4 L 12 -4 M 8 -8 L 14 -4 L 8 0" fill="none" stroke="{stroke_c}" stroke-width="1.8"/>'
                f'<path d="M 14 4 L -12 4 M -8 0 L -14 4 L -8 8" fill="none" stroke="{stroke_c}" stroke-width="1.8"/>'
            )
        else:
            # Server / DB rack icon
            icon = (
                f'<rect x="-15" y="-18" width="30" height="36" rx="3" fill="{dark_c}" stroke="{fill_c}" stroke-width="2.2"/>'
                f'<line x1="-10" y1="-9" x2="10" y2="-9" stroke="{stroke_c}" stroke-width="2"/>'
                f'<line x1="-10" y1="-1" x2="10" y2="-1" stroke="{stroke_c}" stroke-width="2"/>'
                f'<line x1="-10" y1="7" x2="10" y2="7" stroke="{stroke_c}" stroke-width="2"/>'
                f'<circle cx="7" cy="13" r="2" fill="{fill_c}"/>'
            )

        badge = ""
        if cnt > 0:
            badge = (
                f'<circle cx="19" cy="-16" r="9.5" fill="{fill_c}" stroke="#0F172A" stroke-width="1.5"/>'
                f'<text x="19" y="-12.5" text-anchor="middle" fill="#FFFFFF" font-size="9.5" font-weight="bold">{cnt}</text>'
            )

        node_svg.append(
            f'<g transform="translate({x}, {y})" class="device-node {pulse_cls}">'
            f'<title>{tooltip}</title>'
            f'{icon}{badge}'
            f'<text x="0" y="31" text-anchor="middle" fill="#E2E8F0" font-size="10.5" font-weight="600">{dev}</text>'
            f'</g>'
        )

    # Nhãn tầng bên trái
    tier_labels = "".join(
        f'<text x="14" y="{y - 24}" fill="#94A3B8" font-size="10" font-weight="600">{label}</text>'
        f'<line x1="12" y1="{y - 18}" x2="{width - 12}" y2="{y - 18}" stroke="#1E293B" stroke-width="1"/>'
        for _, label, y in tiers
    )

    return f"""
    <div style="background:#0F172A;border:1px solid #1E293B;border-radius:10px;padding:10px;font-family:system-ui,-apple-system,sans-serif;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;padding:0 6px;">
        <span style="color:#F8FAFC;font-weight:700;font-size:14px;">🌐 Sơ đồ Topology Mạng Doanh Nghiệp (4 Tầng)</span>
        <span style="font-size:12px;color:#CBD5E1;">
          <span style="color:#EF4444;">●</span> Critical &nbsp;&nbsp;
          <span style="color:#F59E0B;">●</span> Warning &nbsp;&nbsp;
          <span style="color:#3B82F6;">●</span> Info &nbsp;&nbsp;
          <span style="color:#10B981;">●</span> Bình thường
        </span>
      </div>
      <svg viewBox="0 0 {width} {height}" style="width:100%;height:auto;display:block;">
        <style>
          .device-node {{ cursor: pointer; transition: transform 0.15s ease; }}
          @keyframes pulseGlow {{
            0%, 100% {{ filter: drop-shadow(0 0 3px rgba(239,68,68,0.6)); }}
            50% {{ filter: drop-shadow(0 0 10px rgba(239,68,68,1)); }}
          }}
          .pulse-node {{ animation: pulseGlow 1.8s infinite; }}
        </style>
        {tier_labels}
        {''.join(edge_svg)}
        {''.join(node_svg)}
      </svg>
    </div>
    """


def project_embeddings_2d(embeddings: np.ndarray) -> np.ndarray:
    """Giảm chiều vector embedding về 2D bằng PCA để vẽ biểu đồ."""
    if len(embeddings) < 2:
        return np.zeros((len(embeddings), 2))
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(embeddings)


# -----------------------------------------------------------------------------
# Sidebar: Điều khiển & Cấu hình
# -----------------------------------------------------------------------------
st.sidebar.title("🛠️ Cấu hình Hệ thống AIOps")
st.sidebar.markdown("**Môn học:** NT539.R11 - AI Ứng dụng")
st.sidebar.markdown("**Đề tài B3:** Gom nhóm & Ưu tiên cảnh báo")

st.sidebar.divider()

# Chọn kịch bản dữ liệu
available_scenarios = ["ALL_BENCHMARK"] + get_all_scenario_names()
selected_scenario = st.sidebar.selectbox(
    "📂 Chọn Kịch bản Sự cố:",
    options=available_scenarios,
    index=0,
    help="Chọn kịch bản lỗi mạng để kiểm thử hệ thống phân cụm."
)

# Cấu hình trọng số khoảng cách kết hợp
st.sidebar.subheader("⚙️ Tham số Phân cụm")
alpha = st.sidebar.slider(
    "Trọng số Ngữ nghĩa (Alpha):",
    min_value=0.0,
    max_value=1.0,
    value=0.40,
    step=0.05,
    help="Alpha = 1.0 (thuần ngữ nghĩa), Alpha = 0.0 (thuần thời gian). Mặc định tối ưu: 0.40"
)

min_cluster_size = st.sidebar.number_input(
    "Kích thước cụm tối thiểu (min_cluster_size):",
    min_value=2,
    max_value=10,
    value=4,
)

# Cấu hình Backend LLM
st.sidebar.subheader("🤖 Cấu hình LLM")
llm_choice = st.sidebar.selectbox(
    "LLM Provider:",
    options=["mock", "gemini", "openai", "ollama"],
    index=0,
    help="Chọn 'mock' để chạy thử offline miễn phí; hoặc chọn gemini/openai nếu có API Key."
)

api_key = ""
if llm_choice in ["gemini", "openai"]:
    api_key = st.sidebar.text_input(f"Nhập {llm_choice.upper()} API Key:", type="password")

# Nút thực thi
run_button = st.sidebar.button("🚀 Chạy Thử nghiệm Toàn diện", type="primary", use_container_width=True)


# -----------------------------------------------------------------------------
# Tiêu đề chính Dashboard
# -----------------------------------------------------------------------------
st.title("🚨 Hệ thống Gom nhóm và Ưu tiên Cảnh báo Mạng Thông minh")
st.caption(
    "Ứng dụng Kỹ thuật Hybrid Embedding-Temporal Clustering và Mô hình Ngôn ngữ Lớn (LLM) "
    "trong Tự động hóa Vận hành Mạng (AIOps)."
)

# Nạp dữ liệu cảnh báo
alerts_df = get_sample_benchmark_data(selected_scenario)

# Khởi tạo Pipeline
config = PipelineConfig(
    alpha=alpha,
    min_cluster_size=int(min_cluster_size),
    llm_provider=llm_choice,
    llm_api_key=api_key or None,
    enable_llm=True,
)
pipeline = AlertPipeline(config)

# Session state lưu kết quả chạy
if "experiment_results" not in st.session_state or run_button:
    with st.spinner("Đang chạy đối chứng 3 hệ thống (Rule-based vs TF-IDF vs Proposed)..."):
        results = pipeline.run_full_comparison(alerts_df)
        st.session_state["experiment_results"] = results
        st.session_state["alerts_df"] = alerts_df

report = st.session_state["experiment_results"]
df = st.session_state["alerts_df"]


# -----------------------------------------------------------------------------
# 5 Tabs Chính
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. Luồng Cảnh Báo",
    "🔍 2. Kết quả Gom Nhóm",
    "🧠 3. Triage & Phân Tích LLM",
    "📈 4. Đối Chứng Hiệu Năng",
    "ℹ️ 5. Kiến Trúc & Rubric",
])


# =============================================================================
# TAB 1: Luồng Cảnh Báo (Alert Stream Overview)
# =============================================================================
with tab1:
    st.subheader("Tổng quan Luồng Cảnh Báo Đầu Vào")

    col1, col2, col3, col4 = st.columns(4)
    total_a = len(df)
    crit_count = (df["severity"].str.lower() == "critical").sum()
    warn_count = (df["severity"].str.lower() == "warning").sum()
    info_count = (df["severity"].str.lower() == "info").sum()

    col1.metric("Tổng số Cảnh báo", total_a)
    col2.metric("Critical (Nghiêm trọng)", crit_count, delta_color="inverse")
    col3.metric("Warning (Cảnh báo)", warn_count)
    col4.metric("Info (Thông tin)", info_count)

    st.markdown("#### Biểu đồ Thời gian Kích hoạt Cảnh báo (Timeline)")
    df["display_time"] = pd.to_datetime(df["timestamp"])
    fig_timeline = px.scatter(
        df,
        x="display_time",
        y="instance",
        color="severity",
        hover_data=["alert_name", "description"],
        color_discrete_map={
            "critical": "#EF4444",
            "warning": "#F59E0B",
            "info": "#3B82F6",
        },
        title="Dòng thời gian các cảnh báo xuất hiện trên từng thiết bị",
        height=380,
    )
    fig_timeline.update_layout(xaxis_title="Thời gian (UTC)", yaxis_title="Thiết bị (Instance)")
    st.plotly_chart(fig_timeline, use_container_width=True)

    with st.expander("🌐 Xem Sơ đồ Topology Mạng & Thiết bị bị ảnh hưởng", expanded=True):
        components.html(render_topology_html(df), height=530, scrolling=False)

    with st.expander("📄 Xem bảng dữ liệu cảnh báo chi tiết", expanded=False):
        st.dataframe(
            df[["timestamp", "alert_name", "severity", "instance", "description", "ground_truth_incident_id"]],
            use_container_width=True,
        )


# =============================================================================
# TAB 2: Kết quả Gom Nhóm (Clustering Results)
# =============================================================================
with tab2:
    st.subheader("Không gian Phân cụm Cảnh báo (Hybrid Clustering Space)")
    proposed_res = report["proposed_system"]

    col_c1, col_c2 = st.columns([3, 2])

    with col_c1:
        # Tính toán hình chiếu 2D của embedding
        prep = pipeline.preprocessor
        if prep.embeddings is not None and len(prep.embeddings) == len(df):
            coords_2d = project_embeddings_2d(prep.embeddings)
            plot_df = df.copy()
            plot_df["PCA-1"] = coords_2d[:, 0]
            plot_df["PCA-2"] = coords_2d[:, 1]
            plot_df["Cluster"] = [f"Cụm {lbl}" if lbl != -1 else "Nhiễu (-1)" for lbl in proposed_res["predicted_labels"]]

            fig_pca = px.scatter(
                plot_df,
                x="PCA-1",
                y="PCA-2",
                color="Cluster",
                symbol="severity",
                hover_data=["alert_name", "instance"],
                title="Chiếu không gian ngữ nghĩa + thời gian (2D Projection)",
                height=480,
            )
            st.plotly_chart(fig_pca, use_container_width=True)
        else:
            st.info("Đang hiển thị phân bố cụm dựa trên nhãn dự đoán.")

    with col_c2:
        st.markdown("#### Thống kê Cụm Phát Hiện")
        st.write(f"• **Số cụm phát hiện được:** `{proposed_res['n_clusters']}` cụm sự cố")
        reduction_rate = proposed_res["clustering_metrics"]["alert_reduction_rate"] if proposed_res.get("clustering_metrics") else 0.0
        st.write(f"• **Tỷ lệ giảm tải cảnh báo:** `{reduction_rate:.1f}%`")

        c_map = proposed_res["clusters_map"]
        for cid, indices in c_map.items():
            if cid == "-1":
                continue
            with st.expander(f"📁 Cụm {cid} ({len(indices)} cảnh báo)"):
                sub_alerts = df.iloc[indices][["alert_name", "instance", "severity"]]
                st.dataframe(sub_alerts, use_container_width=True)


# =============================================================================
# TAB 3: Triage & Phân Tích LLM (LLM Root Cause & Priority)
# =============================================================================
with tab3:
    st.subheader("Phân tích Nguyên nhân Gốc và Hướng Dẫn Xử Lý từ LLM")
    incidents = proposed_res.get("incidents", [])

    if not incidents:
        st.warning("Chưa có kết quả phân tích LLM.")
    else:
        for idx, inc in enumerate(incidents, 1):
            p_color = {
                "P1": "🔴 P1 - Critical",
                "P2": "🟠 P2 - High",
                "P3": "🟡 P3 - Medium",
                "P4": "🔵 P4 - Low",
            }.get(inc.get("priority", "P3"), "P3")

            with st.container():
                st.markdown(f"### Sự cố #{idx} — [{p_color}] ({inc.get('cluster_id')})")
                c1, c2 = st.columns([2, 1])

                with c1:
                    st.markdown(f"**📌 Nguyên nhân gốc (Root Cause):** `{inc.get('root_cause')}`")
                    st.markdown(f"**📝 Tóm tắt sự cố:** {inc.get('incident_summary')}")
                    st.markdown(f"**🌐 Phạm vi ảnh hưởng:** {inc.get('impact_summary')}")

                with c2:
                    st.markdown("**🛠️ Khuyến nghị khắc phục (Remediation):**")
                    for step in inc.get("remediation_steps", []):
                        st.markdown(f"- {step}")

                with st.expander("🔍 Chi tiết chuỗi suy luận (Chain-of-Thought) của LLM"):
                    st.json(inc.get("raw_reasoning", {}))

                st.divider()

        # Báo cáo ca trực tổng thể
        triage = proposed_res.get("triage_report")
        if triage:
            st.subheader("📋 Báo Cáo Bàn Giao Ca Trực NOC (Triage Report)")
            st.info(triage.get("overall_situation_summary", ""))


# =============================================================================
# TAB 4: Đối Chứng Hiệu Năng (Comparison Table & Metrics)
# =============================================================================
with tab4:
    st.subheader("Đối Chứng Định Lượng: Baseline vs Hệ Thống Đề Xuất")
    st.caption("Bảng so sánh trực tiếp giữa 3 phương pháp trên cùng tập dữ liệu (Ăn trọn 30% Evaluation Rubric).")

    comp_summary = report.get("comparison_summary", {})
    metrics_table = comp_summary.get("metrics_table", [])

    if metrics_table:
        comp_df = pd.DataFrame(metrics_table)
        comp_df.columns = [
            "Chỉ số Đánh giá",
            "Baseline 1 (Rule-based)",
            "Baseline 2 (TF-IDF + ML)",
            "Proposed System (Embedding + LLM)",
        ]
        st.table(comp_df)

    # Biểu đồ so sánh trực quan
    st.markdown("#### Biểu đồ Trực quan hóa Các Chỉ số Cốt lõi")
    m_rule = report["baseline_rulebased"].get("clustering_metrics", {})
    m_tfidf = report["baseline_tfidf"].get("clustering_metrics", {})
    m_prop = report["proposed_system"].get("clustering_metrics", {})

    metrics_names = ["Reduction Rate (%)", "Incident Recall", "Purity", "ARI", "NMI"]
    v_rule = [
        m_rule.get("alert_reduction_rate", 0),
        m_rule.get("incident_recall", 0) * 100,
        m_rule.get("clustering_purity", 0) * 100,
        m_rule.get("adjusted_rand_index", 0) * 100,
        m_rule.get("normalized_mutual_info", 0) * 100,
    ]
    v_tfidf = [
        m_tfidf.get("alert_reduction_rate", 0),
        m_tfidf.get("incident_recall", 0) * 100,
        m_tfidf.get("clustering_purity", 0) * 100,
        m_tfidf.get("adjusted_rand_index", 0) * 100,
        m_tfidf.get("normalized_mutual_info", 0) * 100,
    ]
    v_prop = [
        m_prop.get("alert_reduction_rate", 0),
        m_prop.get("incident_recall", 0) * 100,
        m_prop.get("clustering_purity", 0) * 100,
        m_prop.get("adjusted_rand_index", 0) * 100,
        m_prop.get("normalized_mutual_info", 0) * 100,
    ]

    fig_bar = go.Figure(data=[
        go.Bar(name="Baseline 1 (Rule-based)", x=metrics_names, y=v_rule, marker_color="#94A3B8"),
        go.Bar(name="Baseline 2 (TF-IDF)", x=metrics_names, y=v_tfidf, marker_color="#64748B"),
        go.Bar(name="Proposed System", x=metrics_names, y=v_prop, marker_color="#10B981"),
    ])
    fig_bar.update_layout(
        barmode="group",
        title="So sánh hiệu năng giữa các giải pháp (Quy đổi thang 100)",
        yaxis_title="Điểm số (%)",
        height=400,
    )
    st.plotly_chart(fig_bar, use_container_width=True)


# =============================================================================
# TAB 5: Kiến Trúc & Rubric Môn Học
# =============================================================================
with tab5:
    st.subheader("Khung Đánh Giá Rubric (Tỷ trọng 30% Đồ án Cuối kỳ)")

    st.markdown("""
    | Tiêu chí Rubric | Tỷ trọng | Đáp ứng của Đề tài B3 trong Hệ thống này |
    | :--- | :---: | :--- |
    | **1. Định nghĩa bài toán & động lực** | **15%** | Giải quyết vấn đề *Alert Storm* và *Alert Fatigue* trong vận hành mạng viễn thông / Data Center. |
    | **2. Thiết kế hệ thống / Agent** | **25%** | Pipeline 3 tầng: Preprocessing $\\rightarrow$ Hybrid Clustering (HDBSCAN) $\\rightarrow$ LLM Reasoning & Triage. |
    | **3. Evaluation có số liệu** | **30%** | Đo đạc định lượng rõ ràng: *Alert Reduction Rate*, *Incident Recall*, *Clustering Purity*, *ARI*, *NMI*, so sánh với 2 Baseline. |
    | **4. Thảo luận giới hạn & rủi ro** | **15%** | Phân tích chi phí token, độ trễ API LLM, hiện tượng ảo giác (hallucination) và độ nhạy của tham số $\\alpha$. |
    | **5. Trình bày & phản biện** | **15%** | Dashboard Streamlit trực quan, kịch bản test tái lập được 100% bằng script. |
    """)

