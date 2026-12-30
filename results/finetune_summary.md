# KẾT QUẢ FINE-TUNING LLM CỤC BỘ — QLORA 4-BIT V2 (GOOGLE COLAB GPU T4)

* **Mô hình gốc:** `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4 + Double Quantization, `fp16`)
* **Cấu hình LoRA:** `r=16, lora_alpha=32, dropout=0.05` trên 7 lớp chiếu (`q/k/v/o/gate/up/down_proj`) → chỉ huấn luyện **`29,933,568 / 3,115,872,256` (`0.9607%`)** tham số.
* **Bộ dữ liệu chống rò rỉ (0% LLM tạo data, sinh bởi `scripts/prepare_finetune_data_v2.py`):**
  * **Train (`871` mẫu):** 36 cụm thật Docker Lab `round_01..04` (+72 tăng cường nhẹ) + 288 mẫu Entity Randomization trên 10 hạ tầng ảo + 90 mẫu P2/P3/P4 + 385 mẫu 11 kịch bản doanh nghiệp (cân bằng P1: 483, P2: 258, P3: 100, P4: 30; đính kèm Topology & SLA).
  * **Validation (`118` mẫu):** 63 mẫu trên **3 hạ tầng Prometheus mới hoàn toàn** + 55 mẫu Enterprise seed độc lập.
  * **Test Hold-out thật (`18` cụm):** 100% cụm thật nguyên bản từ **`round_05` + `round_06`** (khóa chặt khỏi tập Train/Val).

## 1. Diễn biến Hội tụ Loss (2 Epochs · 218 Steps · 2,133,696 Tokens)
| Epoch | Training Loss | Validation Loss (118 Unseen Topo) | Mean Token Accuracy |
| :---: | :---: | :---: | :---: |
| 1 | 0.1131 | 0.1544 | 95.05% |
| 2 | **0.0725** | **0.1485** | **95.30%** |

## 2. Đối chứng 3 Mô hình trên 18 Cụm THẬT Hold-out (`round_05` + `round_06`)
*(Đánh giá tất định `do_sample=False`, `max_length=2560`, `max_new_tokens=512`)*

| Chỉ số đánh giá | Base `Qwen2.5-3B` | Cloud `Groq 120B` (Zero-shot R5) | **QLoRA v2 `Qwen2.5-3B` (On-Prem)** | Cải thiện vs Base |
| :--- | :---: | :---: | :---: | :---: |
| **Valid JSON Rate (%)** | 100.0% | 100.0% | **100.0%** | Giữ vững 100% |
| **Root Cause Host Accuracy (%)** | 33.3% | 77.8% | **100.0%** | **+66.7%** |
| **Priority Accuracy P1–P4 (%)** | 88.9% | 77.8% | **100.0%** | **+11.1%** |
| **Actionability Score (0–1)** | 0.438 | 0.803 | **0.978** | **+0.540** |
| **IP Hallucination Rate (%)** | 0.0% | 0.0% (R1) | **5.6%** (1/18) | Rất thấp |

## 3. Kiểm chứng Tổng quát hóa trên 60 Mẫu Hạ tầng MỚI Hoàn toàn (Unseen Multi-Topology)
*(30 mẫu từ 3 hạ tầng Prometheus tên máy/IP mới + 30 mẫu từ 11 kịch bản Enterprise seed mới)*

| Chỉ số đánh giá | Base `Qwen2.5-3B` | **QLoRA v2 `Qwen2.5-3B`** | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Root Cause Host Accuracy (%)** | 31.7% | **83.3%** *(3 Topo Prom mới: **86.7%**)* | **+51.6%** |
| **Priority Accuracy (%)** | 70.0% | **80.0%** *(3 Topo Prom mới: **96.7%**)* | **+10.0%** |
| **Actionability Score (0–1)** | 0.529 | **0.845** | **+0.316** |
| **IP Hallucination Rate (%)** | 0.0% | **0.0%** | **Tuyệt đối không bịa IP** |
