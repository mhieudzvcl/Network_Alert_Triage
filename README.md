# AIOps Network Alert Clustering, Prioritization & Summarization (Đề tài B3 — NT539.R11)

Hệ thống AIOps tự động gom nhóm cảnh báo lan truyền (Alert Storm), xếp hạng mức ưu tiên sự cố (P1–P4), định vị nguyên nhân gốc (Root Cause) và tóm tắt hướng xử lý cho kỹ sư trực ca NOC, kết hợp **Sentence Embedding (`all-MiniLM-L6-v2`)**, **Adaptive Temporal HDBSCAN** và **Mô hình Ngôn ngữ Lớn (LLM / QLoRA 4-bit)**.

* **Học phần:** NT539.R11 — AI Ứng dụng trong Mạng và Truyền thông (Trường ĐH Công nghệ Thông tin — ĐHQG TP.HCM)
* **Giảng viên hướng dẫn:** PGS.TS. Lê Kim Hùng, ThS. Lê Phạm Hoàng Trung
* **Nhóm thực hiện:** Huỳnh Minh Hiếu (23520477) · Đỗ Ngọc Tường Vân (23521770)

---

## 1. Tổng quan Kiến trúc Hệ thống

```text
[ Hạ tầng Docker Lab Thật (13 Containers · 172.28.0.0/16) ]
   web-nginx · app-api · postgres-db · redis-cache · coredns · net-gateway
   Blackbox Exporter (HTTP/TCP/DNS/ICMP) · cAdvisor · Node Exporter
                               │
                               ▼
            [ Prometheus (11 PromQL Rules, 5s) → Alertmanager Webhook ]
                               │
                               ▼ (JSON stream -> alert-collector:5000)
┌──────────────────────────────────────────────────────────────────────────┐
│ TẦNG 1: TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG (src/preprocessing/)          │
│  • Làm sạch văn bản, ẩn danh IPv4 -> IP_ADDR                             │
│  • Dense Sentence Embedding: all-MiniLM-L6-v2 (384 chiều, L2-normalized) │
│  • Khoảng cách thời gian thích nghi:                                     │
│      D_time(i,j) = 1 - exp(-|t_i - t_j| / tau)                           │
│      tau = min(300, max(30, (t_max - t_min) / 6))                        │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ TẦNG 2: PHÂN CỤM LAI KHÔNG GIÁM SÁT (src/clustering/)                    │
│  • D(i,j) = alpha * D_semantic + (1 - alpha) * D_time   (alpha = 0.40)   │
│  • Temporal HDBSCAN (min_cluster_size=4, min_samples=2) + Noise Reassign │
│  • Đối chứng song song: Baseline 1 (Rule-Based) & Baseline 2 (TF-IDF)    │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ TẦNG 3: SUY LUẬN NGUYÊN NHÂN GỐC & TÓM TẮT LLM (src/llm/ & notebooks/)  │
│  • Chain-of-Thought Prompting + Guardrails chống ảo giác (xuất tiếng Việt│
│    chuẩn JSON, tự thử lại nếu lỗi cú pháp, tự chờ HTTP 429 TPM)          │
│  • Hỗ trợ đa backend: Groq / Google Gemini / OpenAI / Ollama / Mock      │
│  • Nhánh On-premise: Qwen/Qwen2.5-3B-Instruct Fine-tuned QLoRA 4-bit     │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   ▼
       [ Streamlit NOC Command Center (http://localhost:8501 · 5 Tabs) ]
```

> **Cam kết nguồn dữ liệu:** Toàn bộ dữ liệu thực nghiệm hạ tầng thật (**392 cảnh báo thật qua 6 vòng độc lập**) được sinh trực tiếp bởi **Prometheus & Alertmanager** trên cụm 13 container Docker thật khi gieo lỗi hệ thống (`docker stop`, `docker network disconnect`, `tc netem`). **Không sử dụng LLM để sinh tập dữ liệu cảnh báo.**

---

## 2. Tóm tắt Kết quả Thực nghiệm Đã Kiểm chứng

### A. Hạ tầng Docker Lab Thật (6 vòng độc lập · 392 cảnh báo thật · 35 sự cố gieo thật)
| Chỉ số đánh giá (Mean ± Std) | Baseline 1 (Rule-Based) | Baseline 2 (TF-IDF + ML) | **Proposed (Adaptive τ + Groq LLM)** |
| :--- | :---: | :---: | :---: |
| **Alert Reduction Rate (%)** | 90.77 ± 0.73 | 90.77 ± 0.73 | **86.26 ± 0.91** (392 → 54 cụm) |
| **Incident Recall** | 1.000 ± 0.000 | 0.489 ± 0.086 | **0.828 ± 0.014** (29/29 sự cố đa alert) |
| **Incident Precision** | 0.667 ± 0.000 | 0.000 ± 0.000 | **1.000 ± 0.000 (100%)** |
| **Clustering Purity** | 0.473 ± 0.022 | 0.301 ± 0.025 | **0.987 ± 0.006 (98.7%)** |
| **Adjusted Rand Index (ARI)** | 0.071 ± 0.010 | -0.031 ± 0.002 | **0.672 ± 0.076 (gấp 9.5×)** |
| **Normalized Mutual Info (NMI)** | 0.304 ± 0.018 | 0.063 ± 0.005 | **0.838 ± 0.017 (gấp 2.76×)** |
| **LLM Valid JSON / RCA Hit Rate** | N/A | N/A | **100% (45/45)** · **77.8% cụm (86.2% sự cố)** |

### B. Độ ổn định 5 Lần lặp Độc lập & Ablation Study (11 kịch bản · ~216 alerts/lần)
| Phương pháp | Reduction (%) | Recall | Precision | ARI | NMI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Rule-Based | 51.48 ± 1.53 | 1.000 ± 0.000 | 0.944 ± 0.015 | 0.209 ± 0.003 | 0.676 ± 0.007 |
| Baseline 2: TF-IDF + DBSCAN | 76.02 ± 0.19 | 1.000 ± 0.000 | 0.865 ± 0.001 | 0.213 ± 0.009 | 0.674 ± 0.005 |
| Ablation: Pure Semantic ($\alpha=1.0$) | 87.13 ± 0.35 | 1.000 ± 0.000 | 0.626 ± 0.012 | 0.194 ± 0.010 | 0.547 ± 0.005 |
| **Proposed: Hybrid ($\alpha=0.40$)** | **94.54 ± 0.35** | **0.909 ± 0.057** | **1.000 ± 0.000** | **0.715 ± 0.038** | **0.824 ± 0.014** |

### C. Fine-Tuning LLM Thực tế (`Qwen/Qwen2.5-3B-Instruct`, QLoRA 4-bit trên Colab GPU T4)
* LoRA `r=16, alpha=32` (huấn luyện **0.9607%** tham số: 29.9M / 3.1B), 3 Epochs trên 396 train / 99 val (`Val Loss: 0.1961 → 0.1735`, `Token Accuracy: 93.05%`).
* Đánh giá tất định (`do_sample=False`) trên 40 mẫu Validation: **Valid JSON** `82.5% → 100.0%` · **Root Cause Host Acc** `45.0% → 100.0%` · **Priority Acc** `37.5% → 62.5%`.

---

## 3. Cấu trúc Mã nguồn

```text
Network_Alert_Triage/
├── config/
│   ├── alertmanager/alertmanager.yml # Định tuyến Webhook từ Alertmanager -> alert-collector
│   ├── blackbox/blackbox.yml         # Cấu hình probe HTTP, TCP, DNS, ICMP
│   ├── coredns/Corefile              # Zone DNS nội bộ thật (api.internal.local)
│   ├── nginx/default.conf            # Reverse proxy Nginx -> app-api:8000
│   ├── prometheus/
│   │   ├── prometheus.yml            # Cấu hình scrape chu kỳ 5s
│   │   └── alert_rules.yml           # 11 luật PromQL trên metric thật
│   └── .env.example                  # Mẫu biến môi trường API Key
├── notebooks/
│   ├── finetune_lora_colab.ipynb     # Notebook Colab T4 fine-tune QLoRA 4-bit
│   └── finetune_lora_kaggle.ipynb    # Bản tương thích Kaggle GPU
├── results/
│   ├── comparison_summary.md         # Bảng đối chứng phiên chạy gần nhất
│   ├── real_runs_summary.md          # Bảng tổng hợp 6 vòng Docker Lab thật (Mean ± Std)
│   ├── stability_summary.md          # Bảng ổn định 5 lần chạy & Ablation Study
│   └── finetune_summary.md           # Bảng kết quả Fine-tune QLoRA 4-bit
├── scripts/
│   ├── inject_real_fault.py          # Gieo 7 sự cố hạ tầng thật (Docker/Linux tc/stress-ng)
│   ├── run_real_rounds.py            # Tự động thu thập nhiều vòng cảnh báo thật (xáo trộn thứ tự)
│   ├── evaluate_real_rounds.py       # Tính Mean ± Std & Root-Cause Hit Rate qua nhiều vòng thật
│   ├── run_experiment.py             # CLI chạy đối chứng 3 hệ thống (dữ liệu thật hoặc benchmark)
│   ├── run_stability_experiment.py   # Chạy lặp N lần + Ablation Study (Pure Semantic vs Hybrid)
│   ├── prepare_finetune_data.py      # Tạo tập instruction-tuning JSONL (396 train / 99 val)
│   └── evaluate_human_rubric.py      # Xuất bảng Excel 2 người chấm & tính Cohen's Kappa
├── src/
│   ├── clustering/                   # Temporal HDBSCAN + Baseline Rule-Based & TF-IDF
│   ├── dashboard/
│   │   ├── alert_collector.py        # Flask Webhook receiver (cổng 5000) ghi live_alerts.json
│   │   └── app.py                    # Giao diện Streamlit NOC Command Center (5 Tabs)
│   ├── data_generator/               # 11 kịch bản chuẩn & topo 21 node (cho 5-run benchmark)
│   ├── evaluation/metrics.py         # Reduction, Recall, Precision, Purity, ARI, NMI, Hallucination
│   ├── llm/
│   │   ├── llm_client.py             # Multi-backend Client (Groq/Gemini/OpenAI/Ollama) + retry 429/JSON
│   │   ├── prompts.py                # CoT Prompts + Guardrails chống ảo giác (xuất tiếng Việt)
│   │   └── mock_llm.py               # Mock client chạy offline không tốn API
│   ├── preprocessing/preprocessor.py # Chuẩn hóa IP, MiniLM Embedding & Adaptive Temporal Decay
│   ├── real_lab/app_api.py           # Backend API thật kiểm tra kết nối Postgres/Redis/CoreDNS
│   └── pipeline.py                   # Bộ điều phối toàn bộ đường ống AIOps
├── tests/test_pipeline.py            # Unit & Integration Tests tự động (3/3 pass)
├── docker-compose.yml                # Cụm 13 container Docker Lab thật
├── Dockerfile.alert-collector        # Image dịch vụ thu thập Webhook
├── Dockerfile.app-api                # Image Backend API thật
├── Dockerfile.net-gateway            # Image Linux Gateway (iproute2, tc netem, stress-ng)
└── requirements.txt                  # Danh sách thư viện Python
```

---

## 4. Hướng dẫn Cài đặt & Triển khai Chi tiết (Từng bước)

### Yêu cầu hệ thống (Prerequisites)
* **Hệ điều hành:** Windows 10/11 (PowerShell 5.1+) hoặc Linux/macOS.
* **Python:** `3.9` – `3.11` (đã kiểm thử ổn định trên `Python 3.9.13`).
* **Docker Desktop** (bật sẵn nếu chạy cụm Docker Lab thật 13 container).
* **RAM tối thiểu:** 8 GB (khuyến nghị 16 GB khi bật đồng thời 13 container Docker + SentenceTransformer).
* **Khóa API LLM (miễn phí):** Tối thiểu 1 trong 2 khóa `GROQ_API_KEY` (tạo tại [console.groq.com](https://console.groq.com)) hoặc `GEMINI_API_KEY` (tạo tại [aistudio.google.com](https://aistudio.google.com)). Nếu chỉ muốn chạy thử offline, dùng `--llm-provider mock`.

---

### Bước 1: Clone mã nguồn & cài đặt môi trường ảo Python

**Trên Windows (PowerShell):**
```powershell
git clone https://github.com/mhieudzvcl/Network_Alert_Triage.git
cd Network_Alert_Triage

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**Trên Linux / macOS:**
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

Sao chép tệp mẫu và điền khóa API của bạn (tệp `config/.env` đã được đưa vào `.gitignore`, không bao giờ bị đẩy lên Git):

```powershell
copy config\.env.example config\.env
```

Mở `config/.env` và điền khóa API (chỉ cần điền provider bạn muốn dùng):
```ini
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_real_groq_key_here
GEMINI_API_KEY=AIza_your_real_gemini_key_here
OLLAMA_BASE_URL=http://localhost:11434
```

---

### Bước 3: Kiểm tra nhanh toàn hệ thống bằng Unit Test

Chạy bộ kiểm thử tự động để xác nhận các module tiền xử lý, phân cụm, baseline và đánh giá hoạt động chính xác:
```powershell
.\.venv\Scripts\python.exe -m unittest tests\test_pipeline.py -v
```
Kết quả mong đợi: `Ran 3 tests ... OK`.

---

### Bước 4: Triển khai cụm Docker Lab Thật (13 Containers)

Mở **Docker Desktop**, sau đó dựng và khởi chạy toàn bộ 13 container:
```powershell
docker compose up -d --build
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
```

**Bảng cổng truy cập các dịch vụ trong Docker Lab (`172.28.0.0/16`):**
| Dịch vụ | URL / Cổng Host | Chức năng |
| :--- | :--- | :--- |
| **Web Nginx** | `http://localhost:8088/api/health` | Reverse proxy hướng người dùng |
| **Backend App-API** | `http://localhost:8000/health` | API thật kết nối PostgreSQL, Redis, CoreDNS |
| **Prometheus** | `http://localhost:9090/alerts` | Xem 11 luật cảnh báo PromQL thời gian thực |
| **Alertmanager** | `http://localhost:9093` | Xem cảnh báo đang kích hoạt và định tuyến Webhook |
| **Alert Collector** | `http://localhost:5000/alerts` | API hứng Webhook và ghi `results/live_alerts.json` |
| **Blackbox Exporter** | `http://localhost:9115` | Probe HTTP, TCP, DNS, ICMP |
| **cAdvisor / Grafana** | `http://localhost:8080` / `:3000` | Giám sát tài nguyên container & đồ thị (`admin`/`admin123`) |

---

### Bước 5: Gieo sự cố hạ tầng thật (Fault Injection) & Thu thập cảnh báo

#### Cách A — Gieo 1 vòng tiêu chuẩn (~56–68 cảnh báo thật, mất ~6 phút)
```powershell
# Xem danh sách 7 sự cố thật hỗ trợ (db_outage, dns_outage, cache_outage, network_partition, web_outage, network_latency, cpu_stress)
.\.venv\Scripts\python.exe scripts\inject_real_fault.py --action list

# Chạy 1 chuỗi gieo lỗi hoàn chỉnh -> tự lưu results/live_alerts.json & results/live_ground_truth.json
.\.venv\Scripts\python.exe scripts\inject_real_fault.py --action run-suite --duration 35 --cooldown 25

# Hoặc gieo lẻ 1 sự cố bất kỳ (tự động khôi phục sau 35s)
.\.venv\Scripts\python.exe scripts\inject_real_fault.py --action inject --scenario db_outage --duration 35

# Khôi phục khẩn cấp toàn bộ container về trạng thái khỏe mạnh
.\.venv\Scripts\python.exe scripts\inject_real_fault.py --action restore
```

#### Cách B — Thu thập nhiều vòng độc lập (~300–400 cảnh báo thật) & tính Mean ± Std
```powershell
# Thu thập 5 vòng độc lập (tự xáo trộn thứ tự sự cố mỗi vòng, lưu vào results/real_runs/round_XX/)
.\.venv\Scripts\python.exe scripts\run_real_rounds.py --rounds 5 --duration 35 --cooldown 25

# Đánh giá phân cụm + RCA Hit Rate trên tất cả các vòng đã thu (dùng groq hoặc mock)
.\.venv\Scripts\python.exe scripts\evaluate_real_rounds.py --llm-provider groq
```
Kết quả tổng hợp được xuất ra `results/real_runs_summary.md` và `results/real_runs_summary.json`.

---

### Bước 6: Chạy Pipeline AIOps & Đối chứng 3 Hệ thống (CLI)

```powershell
# 1. Chạy trên cảnh báo thật từ Docker Lab với Groq LLM (khuyến nghị)
.\.venv\Scripts\python.exe scripts\run_experiment.py --input-file results\live_alerts.json --llm-provider groq

# 2. Chạy với Google Gemini
.\.venv\Scripts\python.exe scripts\run_experiment.py --input-file results\live_alerts.json --llm-provider gemini --llm-model gemini-3.8-flash

# 3. Chạy thử offline không cần API Key (Mock LLM)
.\.venv\Scripts\python.exe scripts\run_experiment.py --input-file results\live_alerts.json --llm-provider mock

# 4. Tùy chỉnh hằng số thời gian tau thủ công (mặc định: tự thích nghi [30s..300s])
.\.venv\Scripts\python.exe scripts\run_experiment.py --input-file results\live_alerts.json --alpha 0.40 --tau 45 --llm-provider groq

# 5. Chạy kiểm chứng độ ổn định 5 lần độc lập & Ablation Study (11 kịch bản benchmark)
.\.venv\Scripts\python.exe scripts\run_stability_experiment.py --runs 5 --llm-provider mock
```

Sau khi chạy, các tệp kết quả được xuất vào thư mục `results/`:
* `results/full_experiment_report.json`: Báo cáo chi tiết toàn bộ cụm, nhãn và phân tích LLM.
* `results/comparison_summary.md`: Bảng đối chứng 3 hệ thống (Rule-Based, TF-IDF, Proposed).
* `results/metrics_comparison.png`: Biểu đồ cột so sánh hiệu năng 300 DPI.

---

### Bước 7: Khởi chạy Giao diện Trực quan hóa NOC Dashboard (Streamlit)

```powershell
.\.venv\Scripts\streamlit.exe run src\dashboard\app.py
```

Mở trình duyệt tại **`http://localhost:8501`**. Dashboard gồm **5 Tab chức năng**:
1. **🌐 Giám Sát & Topology:** Sơ đồ Topology 4 tầng hiển thị 13 container thật kèm số lượng cảnh báo, biểu đồ Alert Storm Timeline và bảng lọc dữ liệu.
2. **🔍 Phân Cụm Hybrid:** Chiếu không gian vector 384 chiều về 2D bằng PCA, quy mô từng cụm và danh sách cảnh báo thành viên.
3. **🧠 Triage & Phân Tích LLM:** Thẻ sự cố 2 cột tiếng Việt (Nguyên nhân gốc, mức P1–P4, độ tin cậy, thiết bị bị ảnh hưởng, danh sách bước khắc phục đánh số, chuỗi Chain-of-Thought và Báo cáo bàn giao ca trực).
4. **📈 Đối Chứng & Fine-Tune:** Biểu đồ Bar/Radar 3 hệ thống, bảng 6 vòng Docker Lab thật, bảng 5-Run Stability + Ablation và đồ thị hội tụ QLoRA 4-bit.
5. **📋 Kiến Trúc & Rubric:** Bảng đối chiếu SOTA (Alertmanager, AlertStorm, RCACopilot, Xpert) và khung Rubric môn học.

---

### Bước 8: Đánh giá Rubric 2 Người chấm (Cohen's Kappa) & Fine-Tuning QLoRA 4-bit

#### A. Quy trình chấm Rubric 2 người độc lập
```powershell
# 1. Xuất bảng chấm Excel chuẩn hóa từ báo cáo LLM mới nhất (results/human_evaluation_scores.xlsx)
.\.venv\Scripts\python.exe scripts\evaluate_human_rubric.py --init

# 2. Hai thành viên chấm điểm độc lập (1-5) cho 5 tiêu chí vào cột annotator1_* và annotator2_*
# 3. Tính điểm trung bình và hệ số đồng thuận Cohen's Kappa:
.\.venv\Scripts\python.exe scripts\evaluate_human_rubric.py --compute
```

#### B. Tái lập Fine-Tuning QLoRA 4-bit trên Google Colab (GPU T4 miễn phí)
```powershell
# 1. Sinh tập dữ liệu huấn luyện Instruction-Tuning (396 train / 99 val JSONL)
.\.venv\Scripts\python.exe scripts\prepare_finetune_data.py
```
2. Mở Google Colab → chọn Runtime **GPU T4** → tải lên `notebooks/finetune_lora_colab.ipynb` cùng 2 tệp `results/finetune_train.jsonl` và `results/finetune_val.jsonl`.
3. Chạy tuần tự toàn bộ các cell (`Run All`) để huấn luyện `Qwen/Qwen2.5-3B-Instruct` 4-bit NF4 trong 3 epochs và thu bảng đối chứng Base vs Fine-Tuned (`finetune_comparison.json`).

---

## 5. Xử lý Sự cố Thường gặp (Troubleshooting)

* **Lỗi `HTTP 429 rate_limit_exceeded` khi gọi Groq miễn phí:** Gói miễn phí Groq giới hạn 8,000 TPM (token/phút) và 200,000 TPD (token/ngày). `LLMClient` tự động đọc thời gian chờ `"try again in Xs"` để nghỉ và gọi tiếp. Nếu chạm trần TPD trong ngày, hãy đổi sang `--llm-provider gemini` hoặc `--llm-provider ollama` (chạy cục bộ không giới hạn).
* **Lỗi `failed to connect to the docker API` trên Windows:** Hãy mở ứng dụng **Docker Desktop** và đợi biểu tượng trạng thái chuyển sang *Engine running* trước khi chạy `docker compose up -d`.
* **Dừng và dọn dẹp hạ tầng Docker Lab sau khi thử nghiệm:**
  ```powershell
  docker compose down
  ```
