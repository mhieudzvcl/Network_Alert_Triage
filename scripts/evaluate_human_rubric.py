# -*- coding: utf-8 -*-
"""
Human Evaluation & Inter-Annotator Agreement Calculator (Cohen's Kappa)
=======================================================================

Phục vụ tiêu chí đánh giá bắt buộc của đề tài B3:
"Chất lượng tóm tắt chấm theo rubric có ít nhất 2 người chấm."

Cách dùng:
1. Chạy `python scripts/evaluate_human_rubric.py --init` để tạo file Excel
   `results/human_evaluation_scores.xlsx` (định dạng đẹp, tự xuống dòng, không
   lệch cột khi mở bằng Excel trên Windows Việt Nam) và bản sao CSV.
2. Hai thành viên nhóm (Huỳnh Minh Hiếu & Đỗ Ngọc Tường Vân) chấm điểm độc lập
   trên thang 1-5 cho 5 tiêu chí vào file `results/human_evaluation_scores.xlsx`.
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
DEFAULT_XLSX = Path("results/human_evaluation_scores.xlsx")
DEFAULT_CSV = Path("results/human_evaluation_scores.csv")

CRITERIA = [
    ("root_cause_accuracy", "1. Đúng Root Cause (1-5)"),
    ("impact_coverage", "2. Đủ phạm vi ảnh hưởng (1-5)"),
    ("conciseness", "3. Ngắn gọn, rõ ràng (1-5)"),
    ("actionability", "4. Gợi ý khả thi (1-5)"),
    ("hallucination_free", "5. Không bịa đặt (1-5)"),
]


def _write_formatted_xlsx(df: pd.DataFrame, xlsx_path: Path) -> None:
    """Xuất file Excel .xlsx có căn chỉnh độ rộng cột, xuống dòng và tô màu dễ đọc."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "Cham_Diem_Tom_Tat_LLM"

    header_fill = PatternFill(start_color="174A78", end_color="174A78", fill_type="solid")
    a1_fill = PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid")
    a2_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    header_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Segoe UI", size=10)
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    cols = list(df.columns)
    ws.append(cols)
    ws.row_dimensions[1].height = 34

    for col_idx, col_name in enumerate(cols, 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    for row_idx, row in enumerate(df.itertuples(index=False), start=2):
        ws.append(list(row))
        ws.row_dimensions[row_idx].height = 95
        for col_idx, col_name in enumerate(cols, 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = body_font
            cell.border = border
            if col_name in ("cluster_id", "priority"):
                cell.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
            elif col_name.startswith("annotator1_"):
                cell.fill = a1_fill
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif col_name.startswith("annotator2_"):
                cell.fill = a2_fill
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

    # Thiết lập độ rộng cột chuẩn
    width_map = {
        "cluster_id": 12,
        "priority": 10,
        "root_cause": 42,
        "incident_summary": 62,
    }
    for col_idx, col_name in enumerate(cols, 1):
        letter = get_column_letter(col_idx)
        ws.column_dimensions[letter].width = width_map.get(col_name, 18)

    ws.freeze_panes = "E2"

    # Thêm sheet hướng dẫn thang điểm
    guide = wb.create_sheet(title="Huong_Dan_Rubric")
    guide.append(["Tiêu chí", "Mô tả thang điểm (1 = Rất kém, 3 = Trung bình, 5 = Rất tốt)"])
    guide.append(["annotator1_*", "Người chấm 1: Huỳnh Minh Hiếu (cột tô xanh dương nhạt)"])
    guide.append(["annotator2_*", "Người chấm 2: Đỗ Ngọc Tường Vân (cột tô xanh lá nhạt)"])
    for key, label in CRITERIA:
        guide.append([key, label])
    guide.column_dimensions["A"].width = 26
    guide.column_dimensions["B"].width = 70

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx_path)


def init_template(report_path: Path, xlsx_path: Path, csv_path: Path) -> None:
    """Tạo bảng chấm điểm chuẩn Excel (.xlsx) và CSV từ full_experiment_report.json."""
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
        for key, _ in CRITERIA:
            row[f"annotator1_{key}"] = ""
            row[f"annotator2_{key}"] = ""
        rows.append(row)

    df = pd.DataFrame(rows)
    _write_formatted_xlsx(df, xlsx_path)

    # Xuất thêm CSV dùng dấu chấm phẩy (;) để Excel Windows VN mở không lệch cột
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, sep=";", encoding="utf-8-sig")

    print(f"[OK] Đã tạo bảng chấm điểm Excel chuẩn tại: {xlsx_path} ({len(df)} sự cố)")
    print(f"[OK] Đã cập nhật bản CSV (phân tách ';') tại: {csv_path}")


def compute_scores(input_path: Path) -> None:
    """Tính điểm trung bình từng tiêu chí và Cohen's Kappa giữa 2 người chấm."""
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {input_path}. Hãy chạy --init trước.")

    if input_path.suffix.lower() == ".xlsx":
        df = pd.read_excel(input_path, sheet_name=0)
    else:
        # Tự nhận diện dấu phân cách ',' hoặc ';'
        df = pd.read_csv(input_path, sep=None, engine="python")

    print("=" * 76)
    print("  KẾT QUẢ ĐÁNH GIÁ CHẤT LƯỢNG TÓM TẮT (2 NGƯỜI CHẤM ĐỘC LẬP)")
    print("=" * 76)
    print(f"File dữ liệu: {input_path}")
    print(f"Tổng số sự cố được chấm: {len(df)}\n")

    a1_all: List[int] = []
    a2_all: List[int] = []

    print(f"{'Tiêu chí Rubric':<32} | {'Người chấm 1':<12} | {'Người chấm 2':<12} | {'Trung bình':<10}")
    print("-" * 76)
    for key, label in CRITERIA:
        col1 = f"annotator1_{key}"
        col2 = f"annotator2_{key}"
        if df[col1].isna().any() or df[col2].isna().any():
            raise ValueError(
                f"Cột {col1}/{col2} còn ô trống! Hai người chấm cần điền đầy đủ điểm (1-5) trước khi chạy --compute."
            )
        s1 = df[col1].astype(int).tolist()
        s2 = df[col2].astype(int).tolist()
        a1_all.extend(s1)
        a2_all.extend(s2)
        m1, m2 = np.mean(s1), np.mean(s2)
        print(f"{label:<32} | {m1:<12.2f} | {m2:<12.2f} | {(m1 + m2) / 2:<10.2f}")

    if len(set(a1_all)) <= 1 and len(set(a2_all)) <= 1 and a1_all == a2_all:
        kappa = 1.0
    else:
        kappa = cohen_kappa_score(a1_all, a2_all)

    exact_agree = sum(1 for x, y in zip(a1_all, a2_all) if x == y) / max(len(a1_all), 1) * 100.0
    print("-" * 76)
    print(f"Điểm trung bình tổng thể:         {(np.mean(a1_all) + np.mean(a2_all)) / 2:.2f} / 5.00")
    print(f"Tỷ lệ đồng thuận tuyệt đối:       {exact_agree:.1f}%")
    print(f"Hệ số đồng thuận (Cohen's Kappa): {kappa:.4f}")
    print("=" * 76)


def main() -> None:
    parser = argparse.ArgumentParser(description="Human Evaluation Rubric & Cohen's Kappa")
    parser.add_argument("--init", action="store_true", help="Tạo file Excel & CSV mẫu để 2 người chấm")
    parser.add_argument("--compute", action="store_true", help="Tính điểm và Cohen's Kappa")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--file", type=Path, default=DEFAULT_XLSX, help="File .xlsx hoặc .csv để tính điểm")
    args = parser.parse_args()

    if args.init:
        init_template(args.report, DEFAULT_XLSX, DEFAULT_CSV)
    elif args.compute:
        target = args.file if args.file.exists() else DEFAULT_CSV
        compute_scores(target)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
