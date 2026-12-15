# BẢNG ĐỐI CHỨNG HIỆU NĂNG HỆ THỐNG AIOPS (ĐỀ TÀI B3)

**Thời gian chạy:** 2026-12-15T19:43:03.630086+00:00  
**Tổng số cảnh báo thử nghiệm:** 216  

| Chỉ số đánh giá | Baseline 1 (Rule-Based) | Baseline 2 (TF-IDF + ML) | Proposed (Embedding + LLM) |
| :--- | :---: | :---: | :---: |
| **Alert Reduction Rate (%)** | 50.93% | 75.93% | **94.44%** |
| **Incident Recall** | 1.0000 | 1.0000 | **0.9091** |
| **Incident Precision** | 0.9528 | 0.8654 | **1.0000** |
| **Clustering Purity** | 0.9259 | 0.8497 | **0.8491** |
| **Adjusted Rand Index (ARI)** | 0.2070 | 0.2175 | **0.7354** |
| **Normalized Mutual Info (NMI)** | 0.6734 | 0.6783 | **0.8266** |
| **Execution Time (s)** | 0.250s | 0.156s | **692.843s** |
