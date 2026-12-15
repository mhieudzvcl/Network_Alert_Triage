# -*- coding: utf-8 -*-
"""
Human Evaluation & Inter-Annotator Agreement Calculator (Cohen's Kappa)
=======================================================================

Phục vụ tiêu chí đánh giá bắt buộc của đề tài B3:
"Chất lượng tóm tắt chấm theo rubric có ít nhất 2 người chấm."

Cách dùng:
1. Chạy `python scripts/evaluate_human_rubric.py --init` để tạo file mẫu CSV
   từ kết quả `results/full_experiment_report.json`.
2. Hai thành viên nhóm (Huỳnh Minh Hiếu & Đỗ Ngọc Tường Vân) chấm điểm độc lập
   trên thang 1-5 cho 5 tiêu chí vào file `results/human_evaluation_scores.csv`.
3. Chạy `python scripts/evaluate_human_rubric.py --compute` để tính điểm trung bình
   và hệ số đồng thuận Cohen's Kappa cho báo cáo cuối kỳ.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

DEFAULT_REPORT = Path("results/full_experiment_report.json")
DEFAULT_CSV = Path("results/human_evaluation_scores.csv")

CRITERIA = [
    "root_cause_accuracy",   # 1. Tính chính xác nguyên nhân gốc (1-5)
    "impact_coverage",       # 2. Độ đầy đủ phạm vi ảnh hưởng (1-5)
    "conciseness",           # 3. Tính ngắn gọn, súc tích (1-5)
    "actionability",         # 4. Tính hữu dụng của khuyến nghị (1-5)
    "hallucination_free",    # 5. Không bịa đặt thông tin (1-5)
]


def init_template(report_path: Path, csv_path: Path) -> None:
    """Tạo bảng chấm điểm mẫu từ các incident trong full_experiment_report.json."""
    if not report_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {report_path}. Hãy chạy scripts/run_experiment.py trước."
        )

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    incidents = report.get("proposed_system", {}).get("incidents", [])
    rows = []
    for inc in incidents:
        row = {
            "cluster_id": inc.get("cluster_id", ""),
            "priority": inc.get("priority", ""),
            "root_cause": inc.get("root_cause", ""),
            "incident_summary": inc.get("incident_summary", ""),
        }
        for c in CRITERIA:
            row[f"annotator1_{c}"] = 5
            row[f"annotator2_{c}"] = 5
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Đã tạo file mẫu chấm điểm tại: {csv_path} ({len(df)} sự cố)")


def compute_scores(csv_path: Path) -> None:
    """Tính điểm trung bình từng tiêu chí và Cohen's Kappa giữa 2 người chấm."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {csv_path}. Hãy chạy --init trước.")

    df = pd.read_csv(csv_path)
    print("=" * 72)
    print("  KẾT QUẢ ĐÁNH GIÁ CHẤT LƯỢNG TÓM TẮT (2 NGƯỜI CHẤM ĐỘC LẬP)")
    print("=" * 72)
    print(f"Tổng số sự cố được chấm: {len(df)}\n")

    a1_all: List[int] = []
    a2_all: List[int] = []

    print(f"{'Tiêu chí Rubric':<28} | {'Người chấm 1':<12} | {'Người chấm 2':<12} | {'Trung bình':<10}")
    print("-" * 72)
    for c in CRITERIA:
        s1 = df[f"annotator1_{c}"].astype(int).tolist()
        s2 = df[f"annotator2_{c}"].astype(int).tolist()
        a1_all.extend(s1)
        a2_all.extend(s2)
        m1, m2 = np.mean(s1), np.mean(s2)
        print(f"{c:<28} | {m1:<12.2f} | {m2:<12.2f} | {(m1 + m2) / 2:<10.2f}")

    # Nếu tất cả điểm giống hệt nhau, cohen_kappa_score trả về nan -> xử lý an toàn
    if len(set(a1_all)) <= 1 and len(set(a2_all)) <= 1 and a1_all == a2_all:
        kappa = 1.0
    else:
        kappa = cohen_kappa_score(a1_all, a2_all)

    print("-" * 72)
    print(f"Điểm trung bình tổng thể:  {(np.mean(a1_all) + np.mean(a2_all)) / 2:.2f} / 5.00")
    print(f"Hệ số đồng thuận (Cohen's Kappa): {kappa:.4f}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Human Evaluation Rubric & Cohen's Kappa")
    parser.add_argument("--init", action="store_true", help="Tạo file CSV mẫu để 2 người chấm")
    parser.add_argument("--compute", action="store_true", help="Tính điểm và Cohen's Kappa")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    if args.init:
        init_template(args.report, args.csv)
    elif args.compute:
        compute_scores(args.csv)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
