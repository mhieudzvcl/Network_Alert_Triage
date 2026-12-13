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
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from src.data_generator.alert_generator import AlertGenerator
from src.data_generator.fault_scenarios import get_all_scenario_names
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
    value=0.60,
    step=0.05,
    help="Alpha = 1.0 (thuần ngữ nghĩa), Alpha = 0.0 (thuần thời gian). Mặc định tối ưu: 0.60"
)

min_cluster_size = st.sidebar.number_input(
    "Kích thước cụm tối thiểu (min_cluster_size):",
    min_value=2,
    max_value=10,
    value=2,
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

