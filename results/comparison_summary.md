# BẢNG ĐỐI CHỨNG HIỆU NĂNG HỆ THỐNG AIOPS (ĐỀ TÀI B3)

**Thời gian chạy:** 2026-12-22T02:44:00.091167+00:00  
**Tổng số cảnh báo thử nghiệm:** 56  

| Chỉ số đánh giá | Baseline 1 (Rule-Based) | Baseline 2 (TF-IDF + ML) | Proposed (Embedding + LLM) |
| :--- | :---: | :---: | :---: |
| **Alert Reduction Rate (%)** | 89.29% | 89.29% | **87.50%** |
| **Incident Recall** | 1.0000 | 0.6000 | **0.8000** |
| **Incident Precision** | 0.6667 | 0.0000 | **1.0000** |
| **Clustering Purity** | 0.5179 | 0.3519 | **0.9821** |
| **Adjusted Rand Index (ARI)** | 0.0520 | -0.0331 | **0.7344** |
| **Normalized Mutual Info (NMI)** | 0.2744 | 0.0551 | **0.8372** |
| **Execution Time (s)** | 0.015s | 0.016s | **147.375s** |
