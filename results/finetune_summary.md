# KẾT QUẢ FINE-TUNING LLM (QLORA TRÊN GOOGLE COLAB T4 GPU)

* **Mô hình gốc:** `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4)
* **Tham số huấn luyện (LoRA `r=16, alpha=32`):** `29,933,568 / 3,115,872,256` (`0.9607%`)
* **Dữ liệu:** `396` mẫu train / `99` mẫu validation (`1,726,380` tokens qua 3 epochs, thời gian huấn luyện `1:09:41`)

## 1. Diễn biến Loss qua 3 Epochs
| Epoch | Training Loss | Validation Loss | Entropy | Mean Token Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.207450 | 0.196050 | 0.207504 | 92.46% |
| 2 | 0.177891 | 0.176773 | 0.181777 | 92.93% |
| 3 | **0.171262** | **0.173525** | **0.176047** | **93.05%** |

## 2. So sánh Hiệu năng: Base Model vs Fine-Tuned Model (40 mẫu Validation)
| Chỉ số đánh giá | Base `Qwen2.5-3B` | Fine-Tuned `QLoRA` | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Valid JSON Rate (%)** | 82.5% | **100.0%** | **+17.5%** |
| **Priority Accuracy (%)** | 37.5% | **62.5%** | **+25.0%** |
| **Root Cause Host Accuracy (%)** | 45.0% | **100.0%** | **+55.0%** |
| **Avg Latency / cluster (s)** | 25.06s | 25.77s | +0.71s (~2.8%) |
