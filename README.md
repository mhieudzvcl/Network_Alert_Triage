# AIOps Network Alert Clustering, Prioritization & Summarization (Đề tài B3 — NT539.R11)

Hệ thống AIOps tự động gom nhóm cảnh báo lan truyền (**Alert Storm**), xếp hạng mức ưu tiên sự cố (**P1–P4**), suy luận nguyên nhân gốc (**Root Cause Analysis**) và tóm tắt khuyến nghị xử lý cho kỹ sư trực ca NOC — kết hợp **Sentence Embedding (`all-MiniLM-L6-v2`)**, **Adaptive Temporal HDBSCAN**, **Cloud LLM (Groq/Gemini)** và **On-Premise Fine-Tuned QLoRA 4-bit (`Qwen2.5-3B-Instruct`)**.

* **Học phần:** NT539.R11 — AI Ứng dụng trong Mạng và Truyền thông (Trường ĐH Công nghệ Thông tin — ĐHQG TP.HCM)
* **Giảng viên hướng dẫn:** PGS.TS. Lê Kim Hùng · ThS. Lê Phạm Hoàng Trung
* **Nhóm thực hiện:** Huỳnh Minh Hiếu (`23520477`) · Đỗ Ngọc Tường Vân (`23521770`)
* **Video Demo hệ thống:** [Xem trực tuyến trên Google Drive](https://drive.google.com/file/d/1l8XSk9W9yuwFzf1nDIUghbIY3awIAJTr/view?usp=sharing)

---

## 1. Tổng quan Kiến trúc Hệ thống

```text
[ Hạ tầng Docker Lab Thật (13 Containers · Mạng 172.28.0.0/16) ]
  6 dịch vụ 4 tầng: net-gateway → web-nginx → app-api → postgres-db / redis-cache / coredns
  7 giám sát/thu thập: prometheus · alertmanager · blackbox · cadvisor · node-exporter · grafana · alert-collector
                                        │
                                        ▼
               [ Prometheus (11 luật PromQL, 5s) → Alertmanager Webhook ]
                                        │
                                        ▼ (Luồng JSON thật → alert-collector:5000)
┌────────────────────────────────────────────────────────────────────────────────┐
│ TẦNG 1: TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG (src/preprocessing/preprocessor.py)  │
│  • Chuẩn hóa chuỗi, ẩn danh IPv4 tĩnh -> <IP_ADDR> (giữ nguyên IP gốc cho LLM) │
│  • Sentence Embedding: all-MiniLM-L6-v2 (vector 384 chiều, chuẩn hóa L2)       │
│  • Khoảng cách thời gian mũ tự thích nghi:                                     │
│      D_time(i, j) = 1 - exp(-|t_i - t_j| / tau)                                │
│      tau = clip((t_max - t_min) / 6, 30s, 300s)                                │
└───────────────────────────────────────┬────────────────────────────────────────┘
                                        ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│ TẦNG 2: PHÂN CỤM LAI KHÔNG GIÁM SÁT (src/clustering/)                          │
│  • Ma trận khoảng cách lai: D(i, j) = α·D_sem + (1 - α)·D_time   (α = 0.40)    │
│  • Temporal HDBSCAN (metric='precomputed', min_cluster_size=4, min_samples=2)  │
│  • Tái gán điểm biên có kiểm soát (d <= 0.55) & đối chứng Rule-Based / TF-IDF  │
└───────────────────────────────────────┬────────────────────────────────────────┘
                                        ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│ TẦNG 3: SUY LUẬN NGUYÊN NHÂN GỐC & TÓM TẮT (src/llm/ & notebooks/)             │
│  • Nén JSON cụm (-40% token) + đính kèm Topology & chính sách SLA              │
│  • Chain-of-Thought 4 bước + Guardrails cấm ảo giác IP · Retry HTTP 429        │
│  • Cloud API: Groq (openai/gpt-oss-120b) / Gemini / OpenAI / Ollama / Fallback │
│  • On-Premise: Qwen/Qwen2.5-3B-Instruct Fine-tuned QLoRA 4-bit v2 (0.96% param)│
└───────────────────────────────────────┬────────────────────────────────────────┘
                                        ▼
          [ Streamlit NOC Command Center (http://localhost:8501 · 5 Tabs) ]
```

> **Cam kết minh bạch dữ liệu (0% LLM tạo data):** Toàn bộ **392 cảnh báo thật** (6 vòng độc lập) được sinh trực tiếp bởi **Prometheus & Alertmanager** trên cụm 13 container Docker khi gieo sự cố thật (`docker stop`, `docker network disconnect`, `tc netem`). Bộ dữ liệu Fine-Tuning QLoRA v2 (`871 train / 118 val / 18 real hold-out`) cũng được xây dựng **0% bằng LLM** (từ cụm thật + Entity Randomization + bộ sinh luật topo + Runbook Ground Truth xác định).

---

## 2. Kết quả Thực nghiệm Đã Kiểm chứng

### A. Hạ tầng Docker Lab Thật (6 vòng độc lập · 392 cảnh báo thật · 35 sự cố)
| Chỉ số đánh giá (Mean ± Std) | Baseline 1 (Rule-Based) | Baseline 2 (TF-IDF + ML) | **Proposed (Adaptive τ + Groq LLM)** |
| :--- | :---: | :---: | :---: |
| **Alert Reduction Rate (%)** | 90.77 ± 0.73 | 90.77 ± 0.73 | **86.26 ± 0.91** (`392 → 54 cụm`) |
| **Incident Recall** | 1.000 ± 0.000 | 0.489 ± 0.086 | **0.828 ± 0.014** (`29/29 = 100%` đa alert) |
| **Incident Precision** | 0.667 ± 0.000 | 0.000 ± 0.000 | **1.000 ± 0.000 (100%)** |
| **Clustering Purity** | 0.473 ± 0.022 | 0.301 ± 0.025 | **0.987 ± 0.006 (98.7%)** |
| **Adjusted Rand Index (ARI)** | 0.071 ± 0.010 | -0.031 ± 0.002 | **0.672 ± 0.076 (gấp 9.5×)** |
| **Normalized Mutual Info (NMI)** | 0.304 ± 0.018 | 0.063 ± 0.005 | **0.838 ± 0.017 (gấp 2.76×)** |
| **Groq 120B JSON / RCA Hit Rate** | N/A | N/A | **100% (45/45)** · **86.2% sự cố (25/29)** |

### B. Độ ổn định 5 Lần lặp Độc lập & Ablation Study (11 kịch bản · 5 seeds · ~216 alerts/lần)
| Phương pháp | Reduction (%) | Recall | Precision | ARI | NMI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Rule-Based | 51.48 ± 1.53 | 1.000 ± 0.000 | 0.944 ± 0.015 | 0.209 ± 0.003 | 0.676 ± 0.007 |
| Baseline 2: TF-IDF + DBSCAN | 76.02 ± 0.19 | 1.000 ± 0.000 | 0.865 ± 0.001 | 0.213 ± 0.009 | 0.674 ± 0.005 |
| Ablation: Pure Semantic ($\alpha = 1.0$) | 87.13 ± 0.35 | 1.000 ± 0.000 | 0.626 ± 0.012 | 0.194 ± 0.010 | 0.547 ± 0.005 |
| **Proposed: Hybrid ($\alpha = 0.40$)** | **94.54 ± 0.35** | **0.909 ± 0.057** | **1.000 ± 0.000** | **0.715 ± 0.038** | **0.824 ± 0.014** |

> *Ghi chú Ablation:* Tắt thành phần thời gian ($\alpha = 1.0$) làm ARI sụp giảm **-72.9%** (`0.715 → 0.194`) và Precision tụt xuống `0.626`.

### C. Fine-Tuning QLoRA 4-bit v2 On-Premise (`Qwen/Qwen2.5-3B-Instruct` · Colab GPU T4)
* **Cấu hình:** NF4 4-bit + Double Quantization, LoRA `r=16, alpha=32` trên 7 lớp chiếu (**29.93M / 3.12B = 0.9607%** tham số), 2 Epochs (`218 steps`), Val Loss hội tụ **`0.1544 → 0.1485`** (`Token Accuracy: 95.30%`).
* **Dữ liệu chống rò rỉ:** `871` mẫu Train (`round_01..04` thật + Entity Randomization trên 10 hạ tầng ảo + cân bằng P2/P3/P4 + 11 kịch bản DN), `118` mẫu Val (**3 hạ tầng mới hoàn toàn**), `18` cụm thật Hold-out (`round_05 + round_06`).

| Tập kiểm thử (`do_sample=False`) | Base `Qwen2.5-3B` | Cloud `Groq 120B` (Ref) | **QLoRA v2 `Qwen2.5-3B` (On-Prem)** |
| :--- | :---: | :---: | :---: |
| **18 Cụm Thật Hold-out — Root Cause Host** | 33.3% | 77.8% | **100.0% (+66.7%)** |
| **18 Cụm Thật Hold-out — Priority P1–P4** | 88.9% | 77.8% | **100.0% (+11.1%)** |
| **18 Cụm Thật Hold-out — Actionability** | 0.438 | 0.803 | **0.978 (+0.540)** |
| **60 Mẫu Hạ tầng Mới — Root Cause Host** | 31.7% | — | **83.3% (+51.6%)** *(3 Topo Prom mới: 86.7%)* |
| **60 Mẫu Hạ tầng Mới — IP Hallucination** | 0.0% | — | **0.0%** |

### D. Đánh giá Con người Độc lập (Human Rubric — 2 Người chấm)
* **7 cụm sự cố thật × 5 tiêu chí (thang 1–5) = 35 cặp điểm** do 2 thành viên chấm độc lập: Điểm trung bình **`4.53 / 5.00`** (Nguyên nhân gốc `4.14`, Phạm vi `4.50`, Súc tích `4.86`, Khả thi `4.43`, Không ảo giác `4.71`), tỷ lệ trùng khớp **`85.7%`** (`30/35`), **Cohen's Kappa $\kappa = 0.7235$** (*Substantial Agreement*).

---

## 3. Cấu trúc Kho Mã nguồn

```text
Network_Alert_Triage/
├── config/
│   ├── alertmanager/alertmanager.yml    # Định tuyến Webhook Alertmanager -> alert-collector:5000
│   ├── blackbox/blackbox.yml            # Probe HTTP, TCP, DNS, ICMP thực tế
│   ├── coredns/Corefile                 # Zone DNS nội bộ thật (api.internal.local)
│   ├── nginx/default.conf               # Reverse proxy web-nginx -> app-api:8000
│   ├── prometheus/
│   │   ├── prometheus.yml               # Cấu hình scrape chu kỳ 5 giây
│   │   └── alert_rules.yml              # 11 luật PromQL trên metric thật
│   └── .env.example                     # Mẫu cấu hình API Key
├── notebooks/
│   └── finetune_lora_colab_v2.ipynb     # Notebook Google Colab GPU T4 huấn luyện & chấm QLoRA v2
├── results/
│   ├── comparison_summary.md            # Bảng đối chứng phiên chạy gần nhất
│   ├── real_runs_summary.md             # Bảng tổng hợp 6 vòng Docker Lab thật (Mean ± Std)
│   ├── stability_summary.md             # Bảng ổn định 5 lần chạy & Ablation Study
│   └── finetune_summary.md              # Bảng kết quả Fine-Tuning QLoRA 4-bit v2
├── scripts/
│   ├── inject_real_fault.py             # Gieo 7 sự cố thật trên Docker Lab (stop/disconnect/tc/stress)
│   ├── run_real_rounds.py               # Thu thập N vòng cảnh báo thật độc lập (xáo trộn thứ tự)
│   ├── evaluate_real_rounds.py          # Tính Mean ± Std & RCA Hit Rate qua nhiều vòng thật
│   ├── run_experiment.py                # CLI chạy đối chứng 3 hệ thống (dữ liệu thật / benchmark)
│   ├── run_stability_experiment.py      # Chạy 5-Run Stability & Ablation Study (α=1.0 vs α=0.40)
│   ├── prepare_finetune_data_v2.py      # Tạo bộ dữ liệu QLoRA v2 chống rò rỉ (0% LLM tạo data)
│   └── evaluate_human_rubric.py         # Xuất mẫu chấm 2 người & tính Cohen's Kappa
├── src/
│   ├── clustering/
│   │   ├── temporal_clustering.py       # Temporal HDBSCAN + tái gán điểm biên có kiểm soát
│   │   └── baseline_clustering.py       # Baseline 1 (Rule-Based) & Baseline 2 (TF-IDF + DBSCAN)
│   ├── dashboard/
│   │   ├── alert_collector.py           # Flask Webhook receiver (cổng 5000) ghi JSON cảnh báo thật
│   │   └── app.py                       # Giao diện Streamlit NOC Command Center (5 Tabs)
│   ├── data_generator/
│   │   ├── fault_scenarios.py           # Topo mạng doanh nghiệp 21 node & 11 kịch bản chuẩn
│   │   └── alert_generator.py           # Bộ sinh dữ liệu quy tắc (dùng cho 5-Run & Ablation)
│   ├── evaluation/metrics.py            # ARR, Recall, Precision, Purity, ARI, NMI, Hallucination
│   ├── llm/
│   │   ├── llm_client.py                # Multi-backend (Groq/Gemini/OpenAI/Ollama) + retry 429/JSON
│   │   ├── prompts.py                   # CoT 4 bước + Guardrails tiếng Việt chống ảo giác
│   │   └── mock_llm.py                  # Mock LLM chạy offline không cần API Key
│   ├── preprocessing/preprocessor.py    # Ẩn danh IP, MiniLM Embedding (384D) & Adaptive τ
│   ├── real_lab/app_api.py              # Backend API thật kết nối PostgreSQL, Redis, CoreDNS
│   └── pipeline.py                      # Bộ điều phối toàn bộ đường ống AIOps
├── tests/test_pipeline.py               # Unit & Integration Tests tự động (3/3 PASS)
├── docker-compose.yml                   # Hạ tầng 13 container Docker Lab thật
├── Dockerfile.alert-collector           # Image dịch vụ thu thập Webhook
├── Dockerfile.app-api                   # Image Backend API thật
├── Dockerfile.net-gateway               # Image Linux Gateway (iproute2, tc netem, stress-ng)
└── requirements.txt                     # Danh sách thư viện Python
```

---

## 4. Hướng dẫn Cài đặt & Triển khai Từng bước (Reproducibility Guide)

### Yêu cầu môi trường
* **Hệ điều hành:** Windows 10/11 (PowerShell 5.1+) hoặc Linux / macOS.
* **Python:** `3.9` – `3.11` (đã kiểm thử ổn định trên `Python 3.9.13`).
* **Docker Desktop** (cần bật nếu chạy cụm Docker Lab 13 container thật).
* **RAM tối thiểu:** 8 GB (khuyến nghị 16 GB).
* **API Key (tùy chọn, miễn phí):** `GROQ_API_KEY` ([console.groq.com](https://console.groq.com)) hoặc `GEMINI_API_KEY` ([aistudio.google.com](https://aistudio.google.com)). Nếu không có API key, hệ thống vẫn chạy đầy đủ bằng `--llm-provider mock`.

---

### Bước 1: Clone mã nguồn & cài đặt môi trường ảo Python

**Windows (PowerShell):**
```powershell
git clone https://github.com/mhieudzvcl/Network_Alert_Triage.git
cd Network_Alert_Triage

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/mhieudzvcl/Network_Alert_Triage.git
cd Network_Alert_Triage

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

### Bước 2: Cấu hình biến môi trường (`config/.env`)

```powershell
copy config\.env.example config\.env
```

Mở `config/.env` và điền khóa API của provider bạn muốn sử dụng (tệp `config/.env` đã được bỏ qua bởi `.gitignore`):
```ini
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_groq_api_key
GEMINI_API_KEY=AIza_your_gemini_api_key
OLLAMA_BASE_URL=http://localhost:11434
```

---

### Bước 3: Kiểm thử tự động (Unit & Integration Tests)

```powershell
.\.venv\Scripts\python.exe -m unittest tests\test_pipeline.py -v
```
Kết quả chuẩn: `Ran 3 tests ... OK`.

---

### Bước 4: Khởi chạy cụm Docker Lab Thật (13 Containers)

Mở **Docker Desktop**, đợi Engine sẵn sàng rồi chạy:
```powershell
docker compose up -d --build
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
```

| Dịch vụ | URL / Cổng Host | Vai trò |
| :--- | :--- | :--- |
| **Web Nginx** | `http://localhost:8088/api/health` | Reverse Proxy tầng giao tiếp người dùng |
| **App API** | `http://localhost:8000/health` | Backend thật kiểm tra PostgreSQL, Redis, CoreDNS |
| **Prometheus** | `http://localhost:9090/alerts` | Đánh giá 11 luật PromQL thời gian thực (5s) |
| **Alertmanager** | `http://localhost:9093` | Quản lý & đẩy cảnh báo Webhook |
| **Alert Collector** | `http://localhost:5000/alerts` | Nhận JSON Webhook & ghi `results/live_alerts.json` |
| **Blackbox / cAdvisor / Grafana** | `:9115` · `:8080` · `:3000` | Probe mạng, metric container & dashboard (`admin`/`admin123`) |

---

### Bước 5: Gieo sự cố thật & Thu thập cảnh báo

#### Cách 1 — Gieo nhanh 1 sự cố hoặc 1 vòng chuẩn (~6 phút)
```powershell
# Liệt kê 7 sự cố thật hỗ trợ (db_outage, dns_outage, cache_outage, network_partition, web_outage, network_latency, cpu_stress)
.\.venv\Scripts\python.exe scripts\inject_real_fault.py --action list

# Gieo thử 1 sự cố thật trong 25 giây (tự động khôi phục container sau khi kết thúc)
.\.venv\Scripts\python.exe scripts\inject_real_fault.py --action inject --scenario db_outage --duration 25

# Chạy trọn 1 vòng gieo lỗi chuẩn -> lưu results/live_alerts.json & results/live_ground_truth.json
.\.venv\Scripts\python.exe scripts\inject_real_fault.py --action run-suite --duration 35 --cooldown 25

# Khôi phục toàn bộ container về trạng thái khỏe mạnh nếu dừng ngang
.\.venv\Scripts\python.exe scripts\inject_real_fault.py --action restore
```

#### Cách 2 — Tái lập Thực nghiệm Đa vòng (6 vòng độc lập, xáo trộn thứ tự sự cố)
```powershell
# Thu thập 6 vòng cảnh báo thật lưu vào results/real_runs/round_01..06/
.\.venv\Scripts\python.exe scripts\run_real_rounds.py --rounds 6 --duration 35 --cooldown 25

# Đánh giá đối chứng 3 hệ thống (Mean ± Std) & RCA Hit Rate qua tất cả các vòng
.\.venv\Scripts\python.exe scripts\evaluate_real_rounds.py --llm-provider groq
```

---

### Bước 6: Chạy Pipeline Đối chứng, 5-Run Stability & Ablation Study (CLI)

```powershell
# 1. Đối chứng 3 hệ thống trên cảnh báo thật (Groq LLM hoặc --llm-provider mock nếu offline)
.\.venv\Scripts\python.exe scripts\run_experiment.py --input-file results\live_alerts.json --llm-provider groq

# 2. Chạy đối chứng nhanh trên 11 kịch bản chuẩn (không cần bật Docker)
.\.venv\Scripts\python.exe scripts\run_experiment.py --llm-provider mock

# 3. Tái lập thí nghiệm 5-Run Stability & Ablation Study (Pure Semantic α=1.0 vs Hybrid α=0.40)
.\.venv\Scripts\python.exe scripts\run_stability_experiment.py --runs 5 --llm-provider mock
```

---

### Bước 7: Mở Giao diện Điều hành NOC (Streamlit Dashboard)

```powershell
.\.venv\Scripts\streamlit.exe run src\dashboard\app.py
```

Truy cập **`http://localhost:8501`**. Giao diện gồm **5 Tab**:
1. **Tổng quan & Topology:** 5 thẻ KPI tổng hợp, sơ đồ Topology 4 tầng 13 container thật và dòng thời gian Alert Storm.
2. **Phân cụm Hybrid:** Chiếu không gian vector ngữ nghĩa 384D về 2D (PCA) và phân bố kích thước cụm.
3. **Sự cố & Phân tích LLM:** Hàng đợi sự cố ưu tiên P1–P4 kèm thẻ phân tích tiếng Việt 2 cột (nguyên nhân gốc, thiết bị bị ảnh hưởng, 5 bước khắc phục cụ thể, chuỗi suy luận CoT).
4. **Đối chứng & Fine-Tune:** Biểu đồ so sánh 3 hệ thống, biến thiên ARI 6 vòng thật, 5-Run Stability/Ablation và đối chứng 3 chiều QLoRA v2.
5. **Kiến trúc & Rubric:** Sơ đồ đường ống 3 tầng, bảng đối chiếu SOTA và tiêu chí đánh giá.

---

### Bước 8: Tái lập Fine-Tuning QLoRA 4-bit v2 & Human Rubric

#### A. Huấn luyện & Kiểm định QLoRA 4-bit v2 (Google Colab GPU T4 miễn phí)
```powershell
# Sinh 3 tập dữ liệu JSONL chống rò rỉ (0% LLM tạo data):
#   results/finetune_train_v2.jsonl (871 mẫu)
#   results/finetune_val_v2.jsonl (118 mẫu trên 3 hạ tầng mới)
#   results/finetune_test_real_docker.jsonl (18 cụm thật Hold-out vòng 5-6)
.\.venv\Scripts\python.exe scripts\prepare_finetune_data_v2.py
```
Sau đó mở **Google Colab** → chọn Runtime **T4 GPU** → tải lên `notebooks/finetune_lora_colab_v2.ipynb` cùng 3 tệp `.jsonl` trên và bấm **Run All** để huấn luyện `Qwen/Qwen2.5-3B-Instruct` 4-bit NF4 và đánh giá đối chứng 3 chiều (`do_sample=False`, `max_length=2560`, `max_new_tokens=512`).

#### B. Quy trình chấm Rubric 2 người độc lập (Cohen's Kappa)
```powershell
# 1. Tạo bảng chấm chuẩn từ báo cáo LLM mới nhất
.\.venv\Scripts\python.exe scripts\evaluate_human_rubric.py --init

# 2. Hai người chấm độc lập điểm 1-5 cho 5 tiêu chí vào file CSV/Excel rồi tính Cohen's Kappa:
.\.venv\Scripts\python.exe scripts\evaluate_human_rubric.py --compute
```

---

## 5. Xử lý Sự cố Thường gặp (Troubleshooting)

* **Lỗi `HTTP 429 rate_limit_exceeded` với Groq Free Tier:** Groq giới hạn 8,000 TPM và 200,000 TPD. `LLMClient` đã tự đọc thông báo `"try again in Xs"` để đợi và thử lại. Nếu hết hạn mức ngày, hãy chuyển sang `--llm-provider gemini`, `--llm-provider ollama` (cục bộ), hoặc `--llm-provider mock`.
* **Lỗi không kết nối được Docker Daemon trên Windows:** Đảm bảo ứng dụng **Docker Desktop** đang mở ở trạng thái *Engine running* trước khi chạy `docker compose up -d`.
* **Dừng và giải phóng tài nguyên Docker Lab sau khi sử dụng:**
  ```powershell
  docker compose down
  ```
