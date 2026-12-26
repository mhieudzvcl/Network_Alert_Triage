# Network Alert Triage – B3 | Bàn giao nhánh hoàn thiện

**Môn học:** NT539.R11 – AI ứng dụng trong mạng và truyền thông  
**Nhóm:** Huỳnh Minh Hiếu – 23520477; Đỗ Ngọc Tường Vân – 23521770  
**Cập nhật:** 26/12/2026 (UTC+7)  
**Nhánh:** `feat/benchmark10-refinement`  
**Repository:** [mhieudzvcl/Network_Alert_Triage](https://github.com/mhieudzvcl/Network_Alert_Triage)

> **Tình trạng bàn giao (26/12/2026):** hệ thống phân cụm đã đạt 3/3 ngưỡng định lượng trong proposal trên bộ benchmark cố định; đánh giá LLM GPT-OSS-20B mới hoàn thành **2/5 lượt (40%)**, chưa có Accuracy ngữ nghĩa hoặc Cohen's Kappa. Thư mục `results/` nằm trên WSL, cần bàn giao riêng. Đã kiểm tra GitHub: README, cấu hình tối ưu và script đánh giá 10 lượt có trên nhánh; hai script `B3_eval_llm_accuracy5_20b.py` và `B3_run_checkpoint5_20b.py` chưa có trên nhánh tại thời điểm cập nhật, cần đẩy từ WSL. Không thay thế README tổng quan ở gốc repo.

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
| Ground Truth Priority | Đã tạo và freeze | 11 nhãn trong protocol 5 lượt GPT-OSS-20B; cần lưu biên bản nhóm thống nhất và không thay đổi sau khi xem dự đoán |
| Đánh giá pipeline gốc GPT-OSS-20B lặp 5 lần | Đang làm – 2/5 | Lượt 1, 2 đều smoke PASS 12/12. Lượt 3 đang cần khôi phục sau gián đoạn và lỗi xác thực; lượt 4, 5 chưa chạy |
| Checkpoint từng cuộc gọi LLM | Đã bổ sung runner local | Đã kiểm thử gián đoạn giả lập và lưu checkpoint fallback khi chạy thật; chưa xác nhận hoàn tất một lượt thật bằng checkpoint; cần push script mới |
| Human Evaluation, Cohen's Kappa | Chưa có kết quả xác nhận | Hai thành viên chấm độc lập theo 5 tiêu chí của proposal |
| Báo cáo/demo cuối kỳ | Tiếp tục | Hoàn thiện sau khi có kết quả LLM và chấm tay |

**Đánh giá tiến độ theo proposal:** chức năng Lab–Collector–Clustering–LLM–Dashboard đã có minh chứng; ba ngưỡng bắt buộc của phân cụm đạt trên bộ benchmark hiện tại. Chưa thể kết luận đồ án hoàn thành toàn bộ: còn đánh giá độ chính xác ngữ nghĩa, chấm độc lập của hai thành viên, Cohen's Kappa, đánh giá chi phí/độ trễ đầy đủ, dữ liệu kiểm thử độc lập và đóng gói/reproducibility. Topo BGP/OSPF theo mô tả proposal chưa có minh chứng triển khai đầy đủ. Không quy đổi số hạng mục thành tỷ lệ % hoàn thành đồ án tùy ý; 40% ở đây chỉ là tiến độ năm lượt LLM.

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
└── llm_accuracy5_20b_verified/
    ├── priority_reference.csv
    ├── protocol.json              # đã freeze 5 lượt GPT-OSS-20B
    ├── run_01/                    # hoàn thành: status, report, validation, llm_review
    ├── run_02/                    # hoàn thành
    ├── interrupted/               # lưu log lượt 3 mất điện; giữ lỗi 401 khi restart
    ├── run_03/                    # lượt đang xử lý, có thể đang nằm trong interrupted/
    └── run_04/, run_05/           # chưa bắt đầu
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

### 3.4. Tiến độ thực nghiệm pipeline gốc GPT-OSS-20B (5 lượt)

Model được chuyển sang `openai/gpt-oss-20b` trước khi bắt đầu protocol 5 lượt, vẫn chạy pipeline đầy đủ. Không trộn số liệu Accuracy của hai model.

| Lượt | LLM thật | JSON hợp lệ | API call thành công được ghi nhận | Token | Pipeline (giây) | Trạng thái |
|---|---:|---:|---:|---:|---:|---|
| 01 | 12/12 | 12/12 | 13 | 56.051 | 343,204 | PASS |
| 02 | 12/12 | 12/12 | 13 | 54.842 | 731,374 | PASS |
| 03 | Chưa hoàn tất | — | — | Chưa chốt | — | Mất điện/gián đoạn; lần khởi động lại gặp 401 |
| 04 | — | — | — | — | — | Chưa chạy |
| 05 | — | — | — | — | — | Chưa chạy |

Nguồn: `llm_accuracy5_20b_verified/run_01/llm_validation.json` và `run_02/llm_validation.json`, cùng `status.json`. Cả hai lượt có `same_input_bytes`, `same_partition_as_verified`, `same_frozen_configuration`, `batch_triage_real`, `llm_smoke_pass` đều true; pipeline/verify exit code 0.

- **Tiến độ:** 2/5 lượt; 24/60 dự đoán cụm được tạo bằng model thật, chưa chấm đúng/sai.
- **Tổng token 2 lượt hoàn tất:** 110.893 token; trung bình 55.446,5 token/lượt; ba lượt còn lại dự kiến ~166.340 token, chưa tính lượt bị gián đoạn và các phản hồi lỗi. Cần đối chiếu usage/quota của Groq, không dùng ước tính làm số dư thực tế.
- Lượt 2 dùng điều tiết `LLM_RPM=1` nên thời gian cao hơn. Không coi đây là so sánh công bằng tốc độ độc lập của model; không kết luận 20B nhanh hơn 120B hoặc chính xác hơn từ số ít lượt tham chiếu.
- Lượt 3 đầu tiên bị ngắt đột ngột, log ghi 5 cuộc gọi LLM thành công nhưng không có report đầy đủ. Không tái tạo kết quả bị mất từ log. Đã lưu riêng vào `interrupted/`. Lần chạy checkpoint sau đó ghi 3 kết quả `rule_based_fallback` (0 token) do HTTP 401; không tính fallback là dự đoán LLM thật. Trạng thái cuối cùng đã xác nhận: vẫn cần xác minh key và chạy lại lượt 3. Không bỏ lượt dựa trên Accuracy thấp; ghi nhận sự cố kỹ thuật và giữ log.
- **Chưa có** Root Cause Accuracy, Priority Accuracy trung bình ± SD trên 5 lượt hoặc Human Evaluation/Cohen's Kappa. Không suy diễn chúng từ smoke test 12/12.

## 4. Các thay đổi kỹ thuật cần lưu ý

1. **Thu thập cảnh báo thực:** bổ sung các kịch bản ứng dụng, mạng và tài nguyên, khắc phục sự cố cAdvisor không có metric container; CPU stress được kiểm tra qua Prometheus, Alertmanager và Collector.
2. **Timestamp:** lỗi trước đây biến khoảng thời gian thật 1101.912 s thành 1.101912 s do nhầm đơn vị datetime. Dùng phép tính khoảng cách theo giây ổn định với độ phân giải của pandas.
3. **Refinement:** tách seed không tương thích, phân biệt CPU/RAM theo host, tách các khoảng thời gian quá xa, gộp seed tương thích bằng thời gian và khoảng cách hybrid, giữ singleton actionable. Không dùng nhãn Ground Truth để phân cụm trực tiếp. Cấu hình tối ưu cần giữ trong `config/optimized_clustering.json`.
4. **LLM:** Groq hỗ trợ structured JSON; kiểm tra trường bắt buộc và retry có giới hạn nếu phản hồi không hợp lệ. Không coi kết quả fallback là dự đoán LLM thật.
5. **Dashboard/CLI:** sử dụng cùng cấu hình clustering tối ưu; `--no-llm` dùng đánh giá phân cụm không tốn token Groq.
6. **Checkpoint:** runner `B3_run_checkpoint5_20b.py` lưu kết quả mỗi cuộc gọi phân tích cụm và batch triage thành JSON nguyên tử, có manifest kiểm tra hash đầu vào/config/code/model và thứ tự request; replay đúng kết quả đã lưu của cùng lượt, không gọi lại API. Đã test mất điện giả lập sau 5 cuộc gọi (khôi phục 5, gọi mới 8; tổng 13), chưa có xác nhận hoàn tất lượt thật bằng runner mới. Checkpoint không cứu được phản hồi đang gọi hoặc chưa ghi xuống đĩa; fallback đã lưu vẫn là fallback. Nếu resume sau gián đoạn, độ trễ cần ghi chú riêng.
7. **Lỗi vận hành đã gặp:** HTTP 401 (key không hợp lệ/cấu hình môi trường); HTTP 403/1010 với thử nghiệm urllib (curl chính thức trả 200); HTTP 429 do giới hạn TPM 8.000 (điều tiết LLM_RPM=1); HTTP 400 json_validate_failed (thiếu trường schema, retry hữu hạn). Không đổi prompt/model giữa các lượt chính thức.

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
| `scripts/B3_eval_llm_accuracy5_20b.py` | Script 5 lượt đã chạy tại WSL; chưa thấy trên nhánh GitHub, cần push |
| `scripts/B3_run_checkpoint5_20b.py` | Runner checkpoint dùng từ lượt 3; đã kiểm thử giả lập, chưa thấy trên nhánh GitHub, cần push |
| `scripts/B3_eval_llm_compact10.py` | Thử nghiệm LLM rút gọn và điền nhãn; không dùng chạy 5 lượt pipeline gốc |

## 5. Thành viên còn lại chạy lại như thế nào?

### 5.1. Lấy đúng phiên bản code

Nhánh hiện có trên GitHub (cần đồng bộ hai script mới từ WSL trước khi chạy LLM):

```bash
git clone -b feat/benchmark10-refinement https://github.com/mhieudzvcl/Network_Alert_Triage.git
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

## 6. Công việc ưu tiên: hoàn thành đánh giá GPT-OSS-20B gốc 5 lần

Sử dụng pipeline đầy đủ, model `openai/gpt-oss-20b` và protocol đã freeze trong `llm_accuracy5_20b_verified`. **Không rút gọn prompt, không đổi model giữa 5 lượt, không coi fallback là LLM thật.** Đã hoàn thành lượt 1 và 2; giữ nguyên kết quả của chúng. Không chạy lại `prepare` hoặc `freeze` trên protocol hiện có.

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

### 6.2. Kiểm tra file/khôi phục kết nối sau khi restart

Hai script `B3_eval_llm_accuracy5_20b.py` và `B3_run_checkpoint5_20b.py` đã được tạo/cài trên WSL nhưng chưa xuất hiện trên nhánh khi kiểm tra ngày 26/12. Thành viên giữ bản WSL phải push hai script (không push API key, checkpoint và results). Đánh giá tiếp trên **cùng thư mục dữ liệu đã freeze**, không tạo nhãn mới.

```bash
cd ~/Network_Alert_Triage
source .venv/bin/activate
export RUN_DIR="results/benchmark10_20261225_171843"
export EVAL_DIR="$RUN_DIR/llm_accuracy5_20b_verified"
test -f "$EVAL_DIR/protocol.json"
test -f "$EVAL_DIR/priority_reference.csv"
test -f scripts/B3_eval_llm_accuracy5_20b.py
test -f scripts/B3_run_checkpoint5_20b.py

python scripts/B3_run_checkpoint5_20b.py --run-dir "$RUN_DIR" \
  --output-dir "$EVAL_DIR" status
```

Sau mỗi lần mở terminal/khởi động lại WSL, thiết lập key trong cùng terminal. Không nhập key vào command line hoặc commit key.

```bash
read -rsp "Nhap Groq API Key: " GROQ_API_KEY
echo
export GROQ_API_KEY
export LLM_API_KEY="$GROQ_API_KEY"
export LLM_PROVIDER=groq
export LLM_MODEL=openai/gpt-oss-20b
export LLM_BASE_URL="https://api.groq.com/openai/v1"
export LLM_RPM=1

curl -sS --max-time 20 https://api.groq.com/openai/v1/models \
  -H "Authorization: Bearer $GROQ_API_KEY" \
  -o /tmp/groq_models.json -w 'HTTP: %{http_code}\n'
```

HTTP 200 chỉ xác nhận truy cập danh sách model, không thay cho smoke test chat. Kiểm thử nhỏ bằng client pipeline trước khi dùng quota lớn:

```bash
python - <<'PY'
import os
from src.llm.llm_client import LLMClient
client = LLMClient(config={"LLM_PROVIDER": "groq", "LLM_MODEL": "openai/gpt-oss-20b"})
assert client._api_key == os.environ["GROQ_API_KEY"]
assert client._base_url.rstrip("/") == "https://api.groq.com/openai/v1"
client._max_tokens = 512
response, usage = client._call_openai("You are an assistant.", "Reply only OK.")
print("Response:", response, "| Tokens:", usage.total_tokens)
PY
```

Nếu 401/403 thì xử lý xác thực/quyền trước, không tiếp tục retry đến khi hết quota. Nếu 429 thì chờ hạn mức cho phép.

### 6.3. Khôi phục lượt 3 và chạy tiếp bằng checkpoint

**Kiểm tra trước:** nếu `run_03` vẫn chỉ chứa 3 checkpoint fallback 0 token do 401, dừng tiến trình cũ; sau khi preflight thành công, lưu riêng lượt lỗi xác thực để bắt đầu lại lượt 3. Chỉ thực hiện lệnh dưới đây trong trường hợp đã xác nhận thư mục dở dang đó không có dự đoán LLM thật. Nếu `run_03` có checkpoint thật hoặc report hoàn chỉnh thì không di chuyển; runner mới sẽ kiểm tra và resume.

```bash
mkdir -p "$EVAL_DIR/interrupted"
mv "$EVAL_DIR/run_03" \
   "$EVAL_DIR/interrupted/run_03_auth_failed_$(date +%Y%m%d_%H%M%S)"
```

Chạy từng lượt, sau mỗi lượt kiểm tra `llm_validation.json` và Groq Dashboard:

```bash
python -u scripts/B3_run_checkpoint5_20b.py \
  --run-dir "$RUN_DIR" --output-dir "$EVAL_DIR" run --start 3 --end 3

cat "$EVAL_DIR/run_03/llm_validation.json"

# Khi quota cho phép, chạy từng lượt 4 và 5:
python -u scripts/B3_run_checkpoint5_20b.py \
  --run-dir "$RUN_DIR" --output-dir "$EVAL_DIR" run --start 4 --end 4
python -u scripts/B3_run_checkpoint5_20b.py \
  --run-dir "$RUN_DIR" --output-dir "$EVAL_DIR" run --start 5 --end 5
```

Nếu mất điện sau khi đã có checkpoint hợp lệ, thiết lập lại môi trường, kiểm tra `status`, rồi chạy lại đúng lệnh của lượt đang dở. Không xóa checkpoint hoặc đổi code/config/model ở giữa lượt; manifest sẽ từ chối kết quả không khớp. Không khôi phục phản hồi chưa kịp ghi đĩa và không chọn lọc bỏ kết quả thấp.

**Kế hoạch quota:** 2 lượt đã hoàn thành; còn 3 lượt dự kiến ~166.340 token (trung bình 55.446,5/lượt từ hai lượt trước). Model có giới hạn 200K token/ngày và 8K TPM theo thông tin Groq của nhóm; chi phí thực tế/hạn mức còn lại phụ thuộc cả lượt 3 bị gián đoạn, request bị lỗi, cached input và chu kỳ reset. Dự kiến chạy các lượt còn thiếu vào 27–28/12 nếu quota đủ. Không mua thêm hạn mức hoặc chạy nhiều pipeline đồng thời. Không tự ý bỏ lượt đã có dự đoán chỉ vì Accuracy thấp; lưu riêng sự cố mất điện/xác thực không tạo đủ kết quả và ghi rõ lý do trong báo cáo.

### 6.4. Chấm điểm và xuất báo cáo

```bash
python scripts/B3_eval_llm_accuracy5_20b.py \
  --run-dir "$RUN_DIR" --output-dir "$EVAL_DIR" review
code "$EVAL_DIR/root_review.csv"
```

Mỗi lượt có 12 cụm, tổng 60 dòng cần đối chiếu. Root Cause: 1 nếu đúng thiết bị và nguyên nhân gốc khả dĩ; 0 nếu sai hoặc lỗi kỹ thuật. Priority: máy so khớp P1–P4 với nhãn chuẩn đã freeze. Hai thành viên nên chấm độc lập phần Root Cause trước khi thống nhất điểm.

```bash
python scripts/B3_eval_llm_accuracy5_20b.py \
  --run-dir "$RUN_DIR" --output-dir "$EVAL_DIR" score
cat "$EVAL_DIR/accuracy_per_run.csv"
cat "$EVAL_DIR/accuracy_summary.csv"
```

Báo cáo Accuracy trung bình ± độ lệch chuẩn mẫu trên 5 lượt. Xuất thêm tỷ lệ theo 11 sự cố (mọi fragment của cùng sự cố phải đúng). Ghi rõ 60 dự đoán là 5 lượt trên cùng 12 cụm, không phải 60 sự cố độc lập. LLM execution/smoke pass và semantic accuracy là hai kết quả khác nhau.

## 7. Checklist cho hai thành viên trước bảo vệ

- [x] Tạo README bàn giao trên `feat/benchmark10-refinement`, có code cấu hình phân cụm trên nhánh.
- [ ] Push 2 script mới (`B3_eval_llm_accuracy5_20b.py`, `B3_run_checkpoint5_20b.py`) từ WSL; kiểm tra các file khớp với code đã chạy; không merge main tùy tiện.
- [ ] Bàn giao bộ 100 cảnh báo đã được phép chia sẻ, Ground Truth, báo cáo tham chiếu và hash.
- [x] Đã freeze protocol và Priority reference cho GPT-OSS-20B; đã chạy 2/5 lượt thật, smoke PASS.
- [ ] Lưu minh chứng đồng thuận nhãn Priority (không đổi nhãn đã freeze), khắc phục xác thực và hoàn thành 3 lượt còn lại với checkpoint theo quota.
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

**Điểm bàn giao:** Lab, thu thập cảnh báo, baseline, phân cụm tối ưu, kiểm thử 120B và hai lượt 20B thật đã có minh chứng. Ưu tiên tiếp theo: đồng bộ hai script mới lên GitHub, hoàn thành lượt 3–5, chấm Root Cause/Priority, tính Mean ± SD và Human Evaluation/Cohen's Kappa, hoàn thiện báo cáo/demo.
