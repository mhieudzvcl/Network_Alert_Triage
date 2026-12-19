# ĐỒ ÁN MÔN HỌC: AI ỨNG DỤNG TRONG MẠNG VÀ TRUYỀN THÔNG (NT539.R11)

## ĐỀ TÀI B3: GOM NHÓM VÀ ƯU TIÊN CẢNH BÁO MẠNG (ALERT CLUSTERING & PRIORITIZATION)

---

### 1. Giới thiệu Bài toán
Trong các trung tâm dữ liệu (Data Center) và mạng viễn thông, khi một sự cố xảy ra (ví dụ: đứt tuyến cáp core, sập gateway, rò rỉ bộ nhớ), hiện tượng **"Bão cảnh báo" (Alert Storm)** thường xuyên bùng phát. Hàng trăm đến hàng nghìn cảnh báo thứ cấp kích hoạt đồng loạt, gây ra tình trạng **bội thực cảnh báo (Alert Fatigue)** khiến kỹ sư NOC/SRE mất nhiều thời gian để định vị nguyên nhân gốc.

**Hệ thống đề tài B3 giải quyết bài toán trên qua 3 giai đoạn:**
1. **Gom nhóm (Clustering):** Gom các cảnh báo xuất phát từ cùng một nguyên nhân gốc về chung một sự cố (Incident) duy nhất bằng kỹ thuật kết hợp ngữ nghĩa và khoảng cách thời gian (Hybrid Embedding-Temporal Clustering).
2. **Xếp ưu tiên (Prioritizing):** Phân cấp độ ưu tiên (P1, P2, P3, P4) dựa trên mức độ nghiêm trọng và phạm vi ảnh hưởng topology.
3. **Tóm tắt & Gợi ý (Summarizing):** Sử dụng Mô hình Ngôn ngữ Lớn (LLM) để tổng hợp chuỗi sự kiện, giải thích nguyên nhân gốc và đề xuất các bước khắc phục tức thì cho kỹ sư trực ca.

---

### 2. Kiến trúc Hệ thống

```text
[ Luồng Cảnh Báo (Prometheus Alertmanager / Syslog) ]
                       │
                       ▼
┌────────────────────────────────────────────────────────┐
│  TẦNG 1: TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG             │
│  - Làm sạch văn bản, chuẩn hóa thiết bị và thời gian   │
│  - Sentence Embedding: all-MiniLM-L6-v2                │
│  - Temporal Matrix: Khoảng cách thời gian trôi qua     │
└──────────────────────┬─────────────────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────────────────┐
│  TẦNG 2: PHÂN CỤM HYBRID (MACHINE LEARNING)            │
│  - Khoảng cách: D = α * D_semantic + (1-α) * D_time    │
│  - Thuật toán: Temporal HDBSCAN (tự xác định số cụm)   │
│  - Post-processing: Tái gán điểm nhiễu lân cận         │
└──────────────────────┬─────────────────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────────────────┐
│  TẦNG 3: TRIAGE & TỔNG HỢP VỚI LLM                     │
│  - Chain-of-Thought Prompting với Few-shot Examples    │
│  - Backend: Google Gemini / OpenAI / Local Ollama      │
│  - Gán Priority (P1-P4), xác định Root Cause & Action  │
└──────────────────────┬─────────────────────────────────┘
                       │
                       ▼
[ Dashboard Streamlit / Báo Cáo Ca Trực Bàn Giao NOC ]
```

---

### 3. Cấu trúc Thư mục Dự án

```text
Project/
├── config/
│   ├── alertmanager/
│   │   └── alertmanager.yml          # Cấu hình định tuyến và webhook Alertmanager
│   ├── prometheus/
│   │   ├── alert_rules.yml           # 14 luật cảnh báo mạng tiêu chuẩn
│   │   └── prometheus.yml            # Cấu hình thu thập metric hệ thống
│   └── .env.example                  # Mẫu biến môi trường
├── notebooks/
│   └── finetune_lora_colab.ipynb     # Notebook Colab QLoRA fine-tune Qwen2.5-3B
├── scripts/
│   ├── evaluate_human_rubric.py      # Tính điểm trung bình & Cohen's Kappa (2 người chấm)
│   ├── inject_fault.py               # Script gieo lỗi trong môi trường Lab
│   ├── prepare_finetune_data.py      # Sinh tập dữ liệu instruction-tuning JSONL
│   ├── run_experiment.py             # CLI chạy kiểm thử đối chứng 3 hệ thống
│   └── run_stability_experiment.py   # Chạy thực nghiệm lặp nhiều lần (Mean ± Std)
├── tests/
│   └── test_pipeline.py              # Kiểm thử tự động end-to-end cho pipeline
├── src/
│   ├── clustering/
│   │   ├── temporal_clustering.py    # Phân cụm HDBSCAN kết hợp thời gian
│   │   └── baseline_clustering.py    # Baseline 1 (Rule-based) & Baseline 2 (TF-IDF)
│   ├── dashboard/
│   │   ├── alert_collector.py        # Webhook receiver hứng alert từ Alertmanager
│   │   └── app.py                    # Giao diện Streamlit Dashboard tương tác
│   ├── data_generator/
│   │   ├── alert_generator.py        # Bộ sinh cảnh báo chân thực kèm Ground Truth
│   │   └── fault_scenarios.py        # 10 kịch bản sự cố mạng thực tế
│   ├── evaluation/
│   │   └── metrics.py                # Tính toán Reduction Rate, Recall, ARI, Purity
│   ├── llm/
│   │   ├── llm_client.py             # Client kết nối đa backend (Gemini/OpenAI/Ollama)
│   │   ├── mock_llm.py               # Mock client chạy offline kiểm thử không tốn phí
│   │   └── prompts.py                # Mẫu Prompt CoT & Guardrails chống hallucination
│   ├── network_sim/
│   │   └── simulator.py              # Dịch vụ giả lập metric mạng và nhận lệnh gieo lỗi
│   ├── pipeline.py                   # Bộ điều phối toàn bộ luồng AIOps
│   └── preprocessing/
│       └── preprocessor.py           # Tiền xử lý văn bản, Embedding & Ma trận khoảng cách
├── docker-compose.yml                # Dựng toàn bộ môi trường Lab giám sát hoàn chỉnh
├── requirements.txt                  # Danh mục thư viện Python
├── PROPOSAL_B3.md                    # Bản Proposal 2 trang nộp giảng viên
└── README.md                         # Tài liệu hướng dẫn sử dụng
```

---

### 4. Hướng dẫn Cài đặt & Sử dụng

#### Bước 1: Cài đặt môi trường Python
```bash
# Tạo môi trường ảo (khuyến nghị)
python -m venv venv
venv\Scripts\activate      # Trên Windows
# source venv/bin/activate # Trên Linux/macOS

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

#### Bước 2: Chạy thực nghiệm đối chứng định lượng (CLI Runner)
Chạy so sánh đồng thời cả 3 giải pháp trên toàn bộ 10 kịch bản sự cố:
```bash
python scripts/run_experiment.py --scenario ALL --llm-provider mock
```
Kết quả sẽ được in dạng bảng ra màn hình, đồng thời lưu file báo cáo chi tiết vào thư mục `results/`:
- `results/comparison_summary.md` (Bảng số liệu Markdown)
- `results/full_experiment_report.json` (Chi tiết JSON)
- `results/metrics_comparison.png` (Biểu đồ so sánh)

#### Bước 3: Khởi chạy Giao diện Dashboard Trực quan
```bash
streamlit run src/dashboard/app.py
```
Mở trình duyệt tại `http://localhost:8501` để xem giao diện Dashboard với 5 tab chức năng:
- **Tab 1:** Timeline luồng cảnh báo theo thiết bị, mức độ nghiêm trọng và **Sơ đồ Topology mạng 4 tầng (SVG)** trực quan điểm nóng sự cố.
- **Tab 2:** Chiếu không gian phân cụm 2D (PCA) và kiểm tra thành viên từng cụm.
- **Tab 3:** Thẻ sự cố LLM với nhãn P1-P4, Root Cause và các bước khắc phục.
- **Tab 4:** Bảng số liệu đối chứng trực quan giữa Baseline và Hệ thống Đề xuất.
- **Tab 5:** Bảng đối chiếu tiêu chí Rubric.

#### Bước 4: Chạy kiểm thử độ ổn định & Chuẩn bị Fine-tune LLM
```bash
# Chạy kiểm thử tự động
python tests/test_pipeline.py

# Chạy lặp 5 lần độc lập để tính Mean ± Std và Ablation Study
python scripts/run_stability_experiment.py --runs 5 --llm-provider mock

# Sinh tập dữ liệu huấn luyện QLoRA (JSONL) và khởi tạo bảng chấm điểm 2 người
python scripts/prepare_finetune_data.py
python scripts/evaluate_human_rubric.py --init
```

---

### 5. Dựng Môi trường Lab Thực tế với Docker (Tùy chọn)
Để thử nghiệm với Prometheus và Alertmanager thực thụ:
```bash
# Khởi động cụm container giám sát và giả lập thiết bị mạng
docker compose up -d

# Gieo lỗi đứt link core router vào lab
python scripts/inject_fault.py --scenario core_router_link_down

# Phục hồi lab sau khi kiểm thử
python scripts/inject_fault.py --action clear
```

---

### 6. Đáp ứng Khung Đánh giá Rubric (30% Đồ án Cuối kỳ)
1. **Định nghĩa bài toán & động lực (15%):** Phân tích rõ nét hiện tượng Alert Storm và Alert Fatigue trong viễn thông.
2. **Thiết kế hệ thống (25%):** Pipeline phân tầng khoa học, kết hợp điểm mạnh của ML truyền thống (phân cụm nhanh, rẻ) và LLM (suy luận ngữ cảnh, giải thích nguyên nhân).
3. **Evaluation định lượng (30%):** So sánh công bằng với 2 Baseline (Rule-based và TF-IDF), đo đạc đầy đủ các chỉ số: Alert Reduction Rate, Incident Recall, Purity, ARI, NMI.
4. **Giới hạn & rủi ro (15%):** Đánh giá chi phí token, độ trễ API và giải pháp chống ảo giác (hallucination guardrails).
5. **Trình bày & phản biện (15%):** Dashboard trực quan, mã nguồn sạch có kiểm thử tự động, tài liệu đầy đủ.

