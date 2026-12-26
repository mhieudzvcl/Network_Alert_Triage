# Network Alert Triage – B3 | Bàn giao nhánh hoàn thiện

**Môn học:** NT539.R11 – AI ứng dụng trong mạng và truyền thông  
**Nhóm:** Huỳnh Minh Hiếu – 23520477; Đỗ Ngọc Tường Vân – 23521770  
**Cập nhật:** 26/12/2026 (UTC+7)  
**Nhánh dự kiến:** `feat/final-llm-evaluation`  
**Repository:** [mhieudzvcl/Network_Alert_Triage](https://github.com/mhieudzvcl/Network_Alert_Triage)

> **Đọc trước:** Tài liệu này ghi lại kết quả đã chạy trên WSL của nhóm và kế hoạch thực nghiệm tiếp theo. Không thay thế README hướng dẫn tổng quan ở gốc repo. Tại thời điểm soạn, chưa xác nhận toàn bộ các thay đổi WSL đã được push lên nhánh dự kiến. Khi nhận bàn giao, kiểm tra code và bộ dữ liệu trước khi chạy lại.

## 1. Tóm tắt đồ án

**Bài toán:** xử lý Alert Storm. Một sự cố có thể tạo nhiều cảnh báo phụ thuộc, khiến người trực mạng khó xác định lỗi gốc và thứ tự xử lý.

- **Input:** cảnh báo JSON từ Alertmanager hoặc file thực nghiệm (timestamp, alert name, instance, severity, description...).
- **Output:** các cụm Incident, nguyên nhân gốc khả dĩ, mức ưu tiên P1–P4, tóm tắt và gợi ý xử lý.
- **Phương pháp:** kết hợp embedding ngữ nghĩa, khoảng cách thời gian, HDBSCAN, tinh chỉnh cụm (refinement) và LLM.
- **Đối chứng:** Baseline 1 – Rule-Based; Baseline 2 – TF-IDF + ML; Proposed – Embedding + Temporal HDBSCAN + Refinement, có thể bật/tắt LLM.

```mermaid
flowchart LR
    A[Docker Lab] --> B[Prometheus]
    B --> C[Alertmanager]
    C -->|Webhook| D[Alert Collector]
    D --> E[Preprocessing + Embedding]
    E --> F[Temporal HDBSCAN + Refinement]
    F --> G[LLM: Root Cause, Priority, Summary]
    F --> H[Evaluation]
    G --> H
    H --> I[Streamlit / Báo cáo]
```

## 2. Tiến độ tại thời điểm bàn giao

| Hạng mục | Trạng thái | Minh chứng / ghi chú |
|---|---|---|
| Docker Lab và monitoring | Hoàn thành | Docker Compose, Prometheus, Grafana, exporters; dịch vụ API và collector hoạt động |
| Thu thập alert thực qua webhook | Hoàn thành | Prometheus firing → Alertmanager active → Collector nhận cảnh báo |
| Baseline 1, Baseline 2 | Hoàn thành | So sánh trên cùng tập thực nghiệm |
| 10 kịch bản và Ground Truth 11 sự cố | Hoàn thành | 198 cảnh báo thô, 100 cảnh báo duy nhất; tất cả sự cố đều có alert |
| Sửa lỗi timestamp | Hoàn thành | Chuẩn hóa khoảng thời gian về giây, tránh sai đơn vị datetime |
| Tinh chỉnh phân cụm | Hoàn thành | Refinement sau HDBSCAN, kiểm thử cấu hình cố định |
| Benchmark không LLM lặp 10 lần | Hoàn thành | Proposed đạt tiêu chí proposal 10/10, robust pass 10/10 theo báo cáo |
| Tích hợp pipeline và Streamlit | Đã tích hợp | Giữ cấu hình phân cụm tối ưu trong CLI và dashboard |
| Kiểm thử Groq GPT-OSS-120B | Hoàn thành smoke test | 12/12 cụm được LLM thật phân tích, 12/12 đầu ra cấu trúc hợp lệ |
| Ground Truth Priority | Cần xác nhận | Đề xuất 11 nhãn trong mục 6, kiểm tra và freeze trước chạy |
| Đánh giá LLM gốc lặp 5 lần | Chưa hoàn thành | Kế hoạch 26–28/12, phụ thuộc hạn mức token |
| Human Evaluation, Cohen's Kappa | Chưa có kết quả xác nhận | Hai thành viên chấm độc lập theo 5 tiêu chí của proposal |
| Báo cáo/demo cuối kỳ | Tiếp tục | Hoàn thiện sau khi có kết quả LLM và chấm tay |

## 3. Benchmark hiện tại

Thư mục kết quả trên WSL đã sử dụng:

```text
results/benchmark10_20261225_171843/
├── live_alerts.json
├── live_ground_truth.json
├── refinement_verification/
│   ├── comparison_summary.md
│   ├── robust_comparison.csv
│   ├── cluster_mapping.csv
│   └── full_experiment_report.json
├── clustering_stability10_20261226_100853/
│   ├── run_01/
│   └── ... run_10/
├── llm_real_strict_json/
│   ├── llm_validation.json
│   └── llm_review.csv
├── llm_accuracy10/
│   └── priority_reference.csv
└── llm_accuracy5_original/        # thư mục đánh giá 5 lượt dự kiến
```

Cần chuyển bộ dữ liệu và báo cáo lab đã được phép chia sẻ cho thành viên còn lại bằng kênh nội bộ nếu `results/` không có trên GitHub. Không suy diễn kết quả từ các lần chạy cũ hoặc từ dữ liệu khác.

### 3.1. Ground Truth

| Kịch bản | Sự cố | Số cảnh báo |
|---|---|---:|
| 01 | DB Outage | 13 |
| 02 | DNS Outage | 16 |
| 03 | Cache Outage | 8 |
| 04 | Network Partition | 18 |
| 05 | Network Latency | 1 |
| 06 | CPU Stress | 1 |
| 07 | Memory Stress | 2 |
| 08 | Backend Outage | 18 |
| 09 | Nginx Outage | 11 |
| 10 | Dual Incident – Nginx Outage | 11 |
| 10 | Dual Incident – CPU Stress | 1 |
| **Tổng** | **11 sự cố, 10 kịch bản** | **100** |

Kịch bản 10 chủ động dừng Nginx và gây CPU stress đồng thời, là hai nguyên nhân được tiêm lỗi độc lập. Vì vậy hai ID bắt đầu bằng `10_dual_incident-` là đúng; **không đổi ID thành 11**. Một sự cố memory stress được phân thành 2 cụm, nên AI dự đoán 12 cụm thay vì 11 sự cố.

### 3.2. Kết quả lặp 10 lần – không gọi LLM

Cùng một bộ 100 cảnh báo và cùng cấu hình cố định. Giá trị là trung bình ± độ lệch chuẩn mẫu.

| Chỉ số | Baseline 1 | Baseline 2 | Proposed refined |
|---|---:|---:|---:|
| Incident Recall | 0.7273 ± 0.0000 | 0.3636 ± 0.0000 | **1.0000 ± 0.0000** |
| Strict Recall | 0.4545 ± 0.0000 | 0.0000 ± 0.0000 | **1.0000 ± 0.0000** |
| Incident Precision | 0.5556 ± 0.0000 | 0.0000 ± 0.0000 | **1.0000 ± 0.0000** |
| ARI | 0.2761 ± 0.0000 | -0.0156 ± 0.0000 | **0.9991 ± 0.0000** |
| NMI | 0.5813 ± 0.0000 | 0.1213 ± 0.0000 | **0.9967 ± 0.0000** |
| Purity | 0.5100 ± 0.0000 | 0.2062 ± 0.0000 | **1.0000 ± 0.0000** |
| Alert Reduction (%) | 91.00 ± 0.00 | 93.00 ± 0.00 | **88.00 ± 0.00** |
| Số cụm | 9 ± 0 | 7 ± 0 | 12 ± 0 |
| Noise | 0 ± 0 | 3 ± 0 | 0 ± 0 |
| Thời gian (s) | 0.0490 ± 0.0115 | 0.0528 ± 0.0203 | 2.1808 ± 0.1911 |

| Mục tiêu proposal | Kết quả | Đánh giá |
|---|---:|---|
| Alert Reduction 75–90% | 88% | Đạt |
| Incident Recall ≥ 95% | 100% | Đạt |
| ARI > 0.80 | 0.9991 | Đạt |

Proposed: proposal pass **10/10**, robust pass **10/10**. Hai baseline: 0/10 cho cả hai loại pass. Baseline giảm cảnh báo nhiều hơn nhưng phân nhóm kém hơn; không nên so sánh riêng chỉ số reduction mà bỏ qua Recall và ARI.

**Giới hạn:** 10 lượt dùng cùng dữ liệu, không phải 10 bộ lỗi mới. Kết quả cho thấy độ lặp lại trên bộ benchmark này, chưa đủ chứng minh khả năng tổng quát hóa với mạng hoặc sự cố chưa gặp. ARI gần 1 không đồng nghĩa LLM có Accuracy gần 100%.

### 3.3. LLM thật đã chạy được

| Chỉ số smoke test | Kết quả |
|---|---:|
| Provider/model | Groq / openai/gpt-oss-120b |
| Same input, partition, frozen config | true |
| Cụm phân tích bằng LLM thật | 12/12 |
| Cụm có structured output hợp lệ | 12/12 |
| Batch triage thật | true |
| Tổng API call | 13 |
| Tổng token | 56.125 |
| Pipeline elapsed time | 352,44 s |
| LLM smoke test | PASS |

Nguồn: `llm_real_strict_json/llm_validation.json` trên WSL. Smoke test chỉ xác nhận thực thi và cấu trúc đầu ra, **không** đánh giá nguyên nhân hoặc priority đúng/sai.

## 4. Các thay đổi kỹ thuật cần lưu ý

1. **Thu thập cảnh báo thực:** bổ sung các kịch bản ứng dụng, mạng và tài nguyên, khắc phục sự cố cAdvisor không có metric container; CPU stress được kiểm tra qua Prometheus, Alertmanager và Collector.
2. **Timestamp:** lỗi trước đây biến khoảng thời gian thật 1101.912 s thành 1.101912 s do nhầm đơn vị datetime. Dùng phép tính khoảng cách theo giây ổn định với độ phân giải của pandas.
3. **Refinement:** tách seed không tương thích, phân biệt CPU/RAM theo host, tách các khoảng thời gian quá xa, gộp seed tương thích bằng thời gian và khoảng cách hybrid, giữ singleton actionable. Không dùng nhãn Ground Truth để phân cụm trực tiếp. Cấu hình tối ưu cần giữ trong `config/optimized_clustering.json`.
4. **LLM:** Groq hỗ trợ structured JSON; kiểm tra trường bắt buộc và retry có giới hạn nếu phản hồi không hợp lệ. Không coi kết quả fallback là dự đoán LLM thật.
5. **Dashboard/CLI:** sử dụng cùng cấu hình clustering tối ưu; `--no-llm` dùng đánh giá phân cụm không tốn token Groq.

Các file liên quan trong bản WSL đã sử dụng (đối chiếu khi clone/pull):

| File | Vai trò |
|---|---|
| `docker-compose.yml`, `config/prometheus/`, `config/alertmanager/` | Dựng lab và định tuyến alert |
| `scripts/inject_real_fault.py`, `scripts/run_benchmark_10.py` | Gieo lỗi thật và thực nghiệm 10 kịch bản |
| `src/preprocessing/preprocessor.py` | Tiền xử lý và timestamp |
| `src/clustering/temporal_clustering.py`, `src/clustering/incident_refinement.py` | Phân cụm và refinement |
| `src/clustering/baseline_clustering.py`, `src/evaluation/metrics.py` | Baseline và metric |
| `src/pipeline.py`, `config/optimized_clustering.json` | Điều phối/cấu hình phân cụm |
| `src/llm/llm_client.py` | Gọi LLM, parse structured output |
| `src/dashboard/app.py` | Streamlit |
| `scripts/run_experiment.py`, `scripts/benchmark_refinement.py` | Chạy đối chứng |
| `scripts/verify_llm_run.py` | Kiểm chứng model thật, cùng input/partition/config |
| `scripts/B3_eval_llm_accuracy10.py` | Script đánh giá gốc 10 lượt |
| `scripts/B3_eval_llm_accuracy5.py` | Phiên bản 5 lượt cần có trong nhánh (nếu chưa tạo: xem mục 6) |
| `scripts/B3_eval_llm_compact10.py` | Thử nghiệm LLM rút gọn và điền nhãn; không dùng chạy 5 lượt pipeline gốc |

## 5. Thành viên còn lại chạy lại như thế nào?

### 5.1. Lấy đúng phiên bản code

Sau khi nhánh được push:

```bash
git clone -b feat/final-llm-evaluation https://github.com/mhieudzvcl/Network_Alert_Triage.git
cd Network_Alert_Triage
git branch --show-current
git log -1 --oneline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Nếu cài PyTorch/CUDA thất bại do mạng hoặc tải quá lớn, kiểm tra hướng cài CPU phù hợp với máy; không tự ý thay đổi embedding model của benchmark.

### 5.2. Khởi chạy môi trường lab

```bash
docker compose up -d
docker compose ps -a
curl -fsS http://localhost:8088/api/health
curl -fsS http://localhost:5000/health
```

Prometheus: `http://localhost:9090`; Alertmanager: `http://localhost:9093`; Grafana: `http://localhost:3000`. Kiểm tra cAdvisor UP và rule trước khi gieo CPU/RAM.

```bash
docker compose exec -T prometheus promtool check config /etc/prometheus/prometheus.yml
curl -sG http://localhost:9090/api/v1/query \
  --data-urlencode 'query=up{job="cadvisor"}'
```

Nếu muốn tạo dữ liệu hoàn toàn mới, xem `python scripts/run_benchmark_10.py --help` trước khi chạy. Fault injection chỉ được thực hiện trong Docker Lab của nhóm; không chạy trên dịch vụ thật. Không tạo dữ liệu mới cho bài kiểm tra độ ổn định đang dùng bộ dữ liệu cố định.

### 5.3. Chạy lại phân cụm không LLM

Sử dụng đúng thư mục benchmark đã được bàn giao:

```bash
export RUN_DIR="results/benchmark10_20261225_171843"
test -f "$RUN_DIR/live_alerts.json"
test -f "$RUN_DIR/live_ground_truth.json"
test -f config/optimized_clustering.json
sha256sum "$RUN_DIR/live_alerts.json" "$RUN_DIR/live_ground_truth.json" \
  config/optimized_clustering.json

python scripts/run_experiment.py \
  --input-file "$RUN_DIR/live_alerts.json" \
  --ground-truth-file "$RUN_DIR/live_ground_truth.json" \
  --no-llm \
  --output-dir "$RUN_DIR/recheck_no_llm"
```

Mở dashboard:

```bash
streamlit run src/dashboard/app.py
```

Vào `http://localhost:8501`. Kiểm tra timeline cảnh báo/topology, PCA, incident card, so sánh baseline và rubric. Dashboard có thể gọi LLM nếu bật phân tích thật; kiểm soát quota trước khi thực hiện demo.

## 6. Công việc ưu tiên: đánh giá GPT-OSS-120B gốc 5 lần

Chốt sử dụng pipeline đầy đủ, **không rút gọn prompt, không đổi model, không dùng fallback thay cho LLM thật**. Kết quả được lưu riêng với benchmark phân cụm và script compact.

### 6.1. Xác nhận nhãn Priority trước thực nghiệm

Đây là nhãn tham chiếu đề xuất theo tiêu chí môi trường lab: P1 mất dịch vụ thiết yếu; P2 ảnh hưởng đáng kể hoặc rủi ro tài nguyên nghiêm trọng; P3 suy giảm giới hạn; P4 thông tin nhẹ. Nhóm thống nhất nhãn và lý do trước khi xem kết quả của 5 lượt.

| ID sự cố | Priority đề xuất | Lý do |
|---|---|---|
| 01_db_outage-db_outage | P1 | DB thiết yếu mất khả dụng |
| 02_dns_outage-dns_outage | P1 | DNS mất khả dụng |
| 03_cache_outage-cache_outage | P2 | Cache mất khả dụng, ảnh hưởng đáng kể |
| 04_network_partition-network_partition | P1 | Cô lập kết nối app-api |
| 05_network_latency-network_latency | P3 | Độ trễ tăng, chưa xác nhận mất dịch vụ |
| 06_cpu_stress-cpu_stress | P3 | CPU quá tải, chưa xác nhận mất dịch vụ |
| 07_memory_stress-memory_stress | P2 | Áp lực memory nghiêm trọng |
| 08_backend_outage-backend_outage | P1 | Backend mất khả dụng |
| 09_nginx_outage-nginx_outage | P1 | HTTP entrypoint mất khả dụng |
| 10_dual_incident-nginx_outage | P1 | Nginx mất khả dụng |
| 10_dual_incident-cpu_stress | P3 | CPU stress độc lập, chưa xác nhận mất dịch vụ do lỗi này |

Không sửa ID, expected root device, expected fault hoặc Ground Truth gốc. Không tùy ý đổi nhãn để làm Accuracy tăng sau khi chạy.

### 6.2. Chuẩn bị script và freeze

Nếu chưa có file đánh giá 5 lượt, tạo từ script gốc (không sửa nội dung pipeline):

```bash
python - <<'PY'
from pathlib import Path
src = Path("scripts/B3_eval_llm_accuracy10.py")
dst = Path("scripts/B3_eval_llm_accuracy5.py")
if dst.exists():
    raise SystemExit("Script 5 lượt đã tồn tại; kiểm tra trước khi thay đổi.")
s = src.read_text(encoding="utf-8")
assert "N_RUNS = 10" in s
s = s.replace("N_RUNS = 10", "N_RUNS = 5").replace("10-run", "5-run")
s = s.replace("1–10", "1–5").replace("/10", "/5")
s = s.replace("all ten attempts", "all five attempts").replace("120 expected", "60 expected")
dst.write_text(s, encoding="utf-8")
PY
```

```bash
export RUN_DIR="results/benchmark10_20261225_171843"
export EVAL_DIR="$RUN_DIR/llm_accuracy5_original"
mkdir -p "$EVAL_DIR"
# Chỉ sao chép nếu nhãn đã được hai thành viên xác nhận và file đích chưa có.
test -f "$EVAL_DIR/priority_reference.csv" || \
  cp "$RUN_DIR/llm_accuracy10/priority_reference.csv" "$EVAL_DIR/priority_reference.csv"

b3eval5() {
  python -u scripts/B3_eval_llm_accuracy5.py \
    --run-dir "$RUN_DIR" --output-dir "$EVAL_DIR" "$@"
}
b3eval5 freeze
```

Nếu báo thiếu `priority_gt` / `priority_justification`, điền đầy đủ hai cột trong bản CSV đích rồi freeze. Nếu protocol đã tồn tại, không thay đổi file đã freeze. Nếu bắt đầu terminal mới, khai báo lại biến và hàm.

### 6.3. Kế hoạch theo hạn mức Groq

Model dùng khoảng 56.125 token/lượt trong lần smoke test thành công. Với hạn mức 200.000 token/ngày, 5 lượt dự kiến khoảng **280.625 token**. Kiểm tra Groq Dashboard (UTC, có thể chậm cập nhật), hạn mức ngày/phút và dung lượng còn lại trước từng lượt. Token thực tế thay đổi và cached input không tính vào rate limit theo tài liệu Groq. Không mua thêm hạn mức hoặc đổi model giữa chừng.

| Ngày (UTC+7) | Kế hoạch thận trọng | Ước tính token |
|---|---|---:|
| Thứ 7 – 26/12 | Chuẩn bị nhãn, freeze | 0 |
| Chủ nhật – 27/12 | Lượt 1–2 | 112.250 |
| Thứ 2 – 28/12 | Lượt 3–5 | 168.375 |

```bash
# Khi API key đã được cấu hình và còn đủ quota:
b3eval5 run --start 1 --end 2
# Sau khi hạn mức cho phép:
b3eval5 run --start 3 --end 5
```

Dừng nếu gặp HTTP 429/rate limit. Không chọn lọc bỏ lượt đã thực hiện chỉ vì Accuracy thấp. Script giữ lại các lượt đã tạo và các lỗi kỹ thuật; lỗi kỹ thuật được tính không thành công theo protocol. Nếu không thể đủ quota đến hạn báo cáo thì ghi rõ số lượt hoàn tất; không trình bày kết quả giả.

### 6.4. Chấm điểm và xuất báo cáo

```bash
b3eval5 review
code "$EVAL_DIR/root_review.csv"
```

Mỗi lượt có 12 cụm, tổng 60 dòng cần đối chiếu. Root Cause: 1 nếu đúng thiết bị và nguyên nhân gốc khả dĩ; 0 nếu sai hoặc lỗi kỹ thuật. Priority: máy so khớp P1–P4 với nhãn chuẩn đã freeze. Hai thành viên nên chấm độc lập phần Root Cause trước khi thống nhất điểm.

```bash
b3eval5 score
cat "$EVAL_DIR/accuracy_per_run.csv"
cat "$EVAL_DIR/accuracy_summary.csv"
```

Báo cáo Accuracy trung bình ± độ lệch chuẩn mẫu trên 5 lượt. Xuất thêm tỷ lệ theo 11 sự cố (mọi fragment của cùng sự cố phải đúng). Ghi rõ 60 dự đoán là 5 lượt trên cùng 12 cụm, không phải 60 sự cố độc lập. LLM execution/smoke pass và semantic accuracy là hai kết quả khác nhau.

## 7. Checklist cho hai thành viên trước bảo vệ

- [ ] Xác nhận code local đã push đúng nhánh, có đủ script và cấu hình; không merge main tùy tiện.
- [ ] Bàn giao bộ 100 cảnh báo đã được phép chia sẻ, Ground Truth, báo cáo tham chiếu và hash.
- [ ] Đồng thuận nhãn Priority, freeze; chạy đủ 5 lượt LLM thật theo quota.
- [ ] Chấm độc lập Root Cause, Priority và tổng hợp Mean ± SD.
- [ ] Chấm rubric 5 tiêu chí theo proposal: nguyên nhân gốc, phạm vi, súc tích, khả năng thực thi, không ảo giác; tính Cohen's Kappa theo cách chấm đã thống nhất.
- [ ] Lưu token, độ trễ và chất lượng đầu ra, phân biệt fallback.
- [ ] Chuẩn bị demo: gieo lỗi trong lab → Prometheus → Collector → Incident → Priority/Root Cause → bảng đối chứng.
- [ ] Trình bày giới hạn: bộ lab nhỏ, một sự cố RAM bị tách cụm, chưa có đánh giá độc lập trên nhiều dữ liệu; độ trễ LLM cao; chưa xác nhận triển khai đầy đủ topo BGP/OSPF như đề xuất.
- [ ] Đối chiếu các số liệu với proposal và không công bố Accuracy LLM khi chưa chấm xong.

## 8. Quy ước Git và an toàn thông tin

- Nhánh này dành cho bản hoàn thiện; không tự ý sửa `main` hoặc force push.
- Commit code, cấu hình không chứa secret, tài liệu và bảng số liệu tổng hợp đã được nhóm cho phép công khai.
- Không commit API key, `.env`, private key, thư mục ảo `.venv/`, cache, log thô hoặc dữ liệu cảnh báo nhạy cảm trong `results/`.
- Nếu cần chia sẻ file thực nghiệm qua kênh nội bộ, gửi đủ đầu vào và report tham chiếu để có thể tái lập; không chỉ gửi ảnh chụp bảng tổng hợp.
- Mỗi thay đổi thuật toán/prompt/model phải có tên phiên bản hoặc thư mục kết quả mới. Không trộn kết quả compact hoặc model khác với 5 lượt pipeline gốc.

**Điểm bàn giao:** Lab, thu thập cảnh báo, hai baseline, phân cụm tối ưu và smoke test LLM đã có minh chứng. Ưu tiên tiếp theo là thực nghiệm/chấm điểm LLM thật, đánh giá con người và hoàn thiện báo cáo cuối kỳ.
