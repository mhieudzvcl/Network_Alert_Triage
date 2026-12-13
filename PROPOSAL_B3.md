# BẢN ĐỀ XUẤT ĐỒ ÁN CUỐI KỲ (PROJECT PROPOSAL)
## MÔN HỌC: AI ỨNG DỤNG TRONG MẠNG VÀ TRUYỀN THÔNG (NT539.R11)

**Mã đề tài:** B3 — **Tên đề tài:** Gom nhóm và ưu tiên cảnh báo mạng (Alert Clustering and Prioritization)  
**Nhóm thực hiện:** Nhóm sinh viên  
**Giảng viên hướng dẫn:** Bộ môn Mạng máy tính & Truyền thông  
**Độ dài:** Đúng 2 trang tiêu chuẩn học thuật  

---

### 1. ĐẶT VẤN ĐỀ VÀ ĐỘNG LỰC BÀI TOÁN (PROBLEM & MOTIVATION)

* **Bối cảnh thực tế:** Trong các trung tâm dữ liệu (Data Center) và hệ thống mạng viễn thông quy mô lớn, khi một sự cố hạ tầng xảy ra (như đứt tuyến cáp quang chính, sập Core Router hay nghẽn switch phân phối), hiện tượng **"Bão cảnh báo" (Alert Storm)** bùng phát ngay lập tức. Hàng trăm đến hàng nghìn cảnh báo thứ cấp kích hoạt đồng loạt từ các tầng dịch vụ phụ thuộc.
* **Vấn đề cốt lõi:** Kỹ sư trực ca (NOC/SRE) rơi vào trạng thái **"Bội thực cảnh báo" (Alert Fatigue)**, dẫn đến việc không thể xác định đâu là nguyên nhân gốc (Root Cause), tốn nhiều giờ đồng hồ để rà soát thủ công, làm tăng thời gian phục hồi dịch vụ (MTTR) và đối mặt nguy cơ bỏ sót các sự cố nghiêm trọng tiềm ẩn.
* **Mục tiêu của đề tài:** Xây dựng hệ thống tự động tiếp nhận luồng cảnh báo mạng, gom nhóm các cảnh báo bắt nguồn từ cùng một nguyên nhân thành một sự cố (Incident) duy nhất, tự động gán cấp độ ưu tiên (P1-P4) và sử dụng LLM để tóm tắt ngắn gọn cùng khuyến nghị hành động khắc phục cho kỹ sư vận hành.

---

### 2. ĐẦU VÀO, ĐẦU RA VÀ MÔI TRƯỜNG TRIỂN KHAI (I/O & ENVIRONMENT)

* **Đầu vào (Input):** Luồng cảnh báo thời gian thực dạng JSON/Syslog từ hệ thống giám sát. Mỗi cảnh báo gồm: `timestamp`, `alert_name`, `instance` (tên node/thiết bị), `severity` (critical, warning, info), `description` và các nhãn topology (`labels`).
* **Đầu ra (Output):** Danh sách các sự cố (Incidents) đã được gom nhóm. Mỗi sự cố bao gồm:
  1. *Danh sách các cảnh báo thành viên liên quan.*
  2. *Cấp độ ưu tiên (Priority: P1 - P4).*
  3. *Bản tóm tắt sự cố (3-5 câu): Nguyên nhân gốc khả dĩ, phạm vi ảnh hưởng và các bước hành động khuyến nghị.*
* **Dữ liệu & Môi trường triển khai:**
  * **Môi trường Lab:** Triển khai bằng Docker Compose / Containerlab mô phỏng topo mạng doanh nghiệp (Core Routers, Distribution Switches, Edge Servers). Tích hợp cụm công cụ chuẩn công nghiệp: **Prometheus** (thu thập metric), **Alertmanager** (định tuyến alert) và **Node Exporter**.
  * **Kịch bản gieo lỗi chủ đích (Fault Injection):** Thiết kế 10 kịch bản sự cố thực tế có kiểm soát (Đứt link core, nghẽn đường truyền DDoS, sập DNS, cạn RAM/OOM, đứt phiên BGP...). Nhờ tự gieo lỗi, nhóm có **Ground Truth chính xác 100%** (biết trước thời điểm, thiết bị và nguyên nhân gốc thật sự) để đánh giá định lượng.

---

### 3. KIẾN TRÚC HỆ THỐNG ĐỀ XUẤT (PROPOSED SYSTEM)

Hệ thống kết hợp hài hòa giữa Machine Learning truyền thống (tốc độ cao, chi phí thấp) và Sức mạnh suy luận của LLM qua **Pipeline 3 tầng**:

```text
[ Luồng Cảnh Báo ] ──> [ Tầng 1: Tiền xử lý & Trích xuất Đặc trưng ]
                           ├── Chuẩn hóa thông tin thực thể, thời gian
                           └── Sentence Embedding (all-MiniLM-L6-v2) + Temporal Distance
                       ──> [ Tầng 2: Phân cụm Hybrid (Machine Learning) ]
                           ├── Ma trận khoảng cách: D = α*D_semantic + (1-α)*D_time (α = 0.6)
                           └── Temporal HDBSCAN (Tự động nhận diện số cụm, lọc nhiễu)
                       ──> [ Tầng 3: Triage, Phân tích & Tóm tắt bằng LLM ]
                           ├── Prompt Chain-of-Thought (CoT) có Guardrails chống ảo giác
                           └── Xuất Incident Report (Priority, Root Cause, Action Plan)
```

---

### 4. HỆ THỐNG ĐỐI CHỨNG (BASELINES FOR COMPARISON)

Để chứng minh tính vượt trội và sự cần thiết của giải pháp AI/LLM, đề tài xây dựng **2 hệ thống đối chứng (Baselines)** chạy song song trên cùng một tập dữ liệu:

1. **Baseline 1 — Hệ thống Luật truyền thống (Rule-based, Không dùng AI/LLM):**
   * *Cơ chế gom nhóm:* Gom các cảnh báo có cùng thuộc tính `instance` (cùng thiết bị) và xuất hiện trong cùng khung thời gian 5 phút (`time_window = 300s`).
   * *Xếp ưu tiên & Tóm tắt:* Gán ưu tiên theo nhãn tĩnh (`critical` $\rightarrow$ P1); tóm tắt bằng cách ghép chuỗi mẫu (template string).
   * *Hạn chế:* Không thể nhận diện được các sự cố lan truyền chéo thiết bị (ví dụ: Router sập kéo theo 10 máy chủ con cảnh báo mất kết nối).
2. **Baseline 2 — Machine Learning cổ điển (TF-IDF + DBSCAN, Không dùng LLM):**
   * *Cơ chế:* Vector hóa văn bản bằng TF-IDF và phân cụm bằng DBSCAN thuần túy; trích xuất câu mô tả đại diện làm tóm tắt.
   * *Hạn chế:* Bỏ sót ngữ nghĩa sâu giữa các thuật ngữ mạng khác nhau và không có khả năng suy luận nguyên nhân gốc.
3. **Proposed System — Hệ thống Đề xuất (Embedding + Temporal HDBSCAN + LLM Reasoning):**
   * Khắc phục hoàn toàn việc tách rời chuỗi cascade đa thiết bị và đưa ra hướng dẫn khắc phục thông minh cho người trực ca.

---

### 5. PHƯƠNG PHÁP ĐÁNH GIÁ ĐỊNH LƯỢNG (EVALUATION METRICS)

Thực hiện đo đạc khách quan theo đúng yêu cầu syllabus và rubric môn học (30% tỷ trọng):

| Nhóm Chỉ số | Tên Chỉ số & Công thức | Ý nghĩa & Mục tiêu Đạt được |
| :--- | :--- | :--- |
| **Hiệu quả gom cụm** | **Alert Reduction Rate (%)**<br>$\frac{N_{\text{alerts}} - N_{\text{incidents}}}{N_{\text{alerts}}} \times 100\%$ | Tỷ lệ giảm tải số lượng mục mà kỹ sư trực phải đọc.<br>*(Mục tiêu: Giảm từ 75% - 90%).* |
| **Độ bao phủ sự cố** | **Incident Recall** | Tỷ lệ các sự cố gốc được hệ thống nhận diện đầy đủ.<br>*(Bắt buộc: $\ge 95\%$, không bỏ sót sự cố nghiêm trọng).* |
| **Độ chính xác cụm** | **Purity & Adjusted Rand Index (ARI)** | Đo lường độ đồng nhất giữa các cụm dự đoán so với nhãn Ground Truth thực tế. *(Mục tiêu ARI $\ge 0.80$).* |
| **Chất lượng Tóm tắt LLM** | **Human Evaluation Rubric**<br>(Thang điểm 1 - 5, có 2 người chấm độc lập) | Chấm theo 5 tiêu chí: (1) Đúng nguyên nhân gốc; (2) Đầy đủ phạm vi ảnh hưởng; (3) Ngắn gọn; (4) Khả thi hành động; (5) Không ảo giác (Hallucination-free). Tính độ đồng thuận Cohen's Kappa. |
| **Hiệu năng Hệ thống** | **Latency & Token Cost** | Đo thời gian xử lý và chi phí API tính trên 1.000 alerts. |

---

### 6. KẾ HOẠCH TRIỂN KHAI CHI TIẾT THEO TUẦN (WEEKLY MILESTONES)

| Tuần / Mốc | Nhiệm vụ Trọng tâm | Sản phẩm Đầu ra Hoàn thành |
| :---: | :--- | :--- |
| **Buổi 5** | • Nộp Proposal đề tài B3.<br>• Họp phân công chi tiết vai trò từng thành viên. | Bản Proposal hoàn chỉnh nộp giảng viên. |
| **Buổi 6 - 7** | • Dựng môi trường Lab (Docker, Prometheus, Alertmanager).<br>• Lập trình 10 kịch bản gieo lỗi và thu thập tập dữ liệu Ground Truth.<br>• Xây dựng và đo đạc kết quả của **Baseline 1 (Rule-based)**. | Repository mã nguồn; Bộ dataset alert có gán nhãn Ground Truth; Kết quả Baseline 1. |
| **Buổi 8 - 9**<br>*(Checkpoint)* | • Cài đặt pipeline tiền xử lý (Embedding) và phân cụm (HDBSCAN).<br>• Cài đặt **Baseline 2 (TF-IDF)** và tích hợp Module LLM Triage.<br>• Chạy thử nghiệm trên các sự cố đầu tiên để chuẩn bị Checkpoint. | **Báo cáo Checkpoint Buổi 9**: Prototype demo chạy được, có kết quả đối chứng sơ bộ. |
| **Buổi 10 - 11** | • Tinh chỉnh Prompt (Few-shot/CoT), tối ưu siêu tham số $\alpha$.<br>• Chạy toàn bộ Benchmark kiểm thử định lượng lớn.<br>• Thực hiện chấm chéo đánh giá tóm tắt giữa 2 người chấm độc lập. | Bảng số liệu hoàn chỉnh, biểu đồ đối chứng hiệu năng giữa 3 hệ thống. |
| **Buổi 12 - 14**<br>*(Báo cáo cuối kỳ)* | • Hoàn thiện Báo cáo tổng kết đồ án (6 - 10 trang).<br>• Hoàn thiện Giao diện Dashboard (Streamlit) phục vụ trình diễn trực tiếp.<br>• Soạn Slide thuyết trình và chuẩn bị phản biện bảo vệ đồ án. | Báo cáo hoàn chỉnh, Video demo, Dashboard trực tiếp, Slide bảo vệ. |

