# -*- coding: utf-8 -*-
"""
Thu thập NHIỀU VÒNG cảnh báo thật từ Docker Lab (mỗi vòng = 1 chuỗi gieo lỗi độc lập).

Mỗi vòng: xóa bộ đệm collector -> gieo lần lượt các sự cố (thứ tự xáo trộn theo seed)
-> lưu live_alerts.json + live_ground_truth.json vào results/real_runs/round_XX/.
Sau đó chạy scripts/evaluate_real_rounds.py để tính Mean ± Std trên dữ liệu thật.

Yêu cầu: Docker Desktop đang chạy và `docker compose up -d` đã khởi động đủ 13 container.

Cách dùng:
    python scripts/run_real_rounds.py --rounds 5
    python scripts/run_real_rounds.py --rounds 3 --duration 30 --cooldown 20
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inject_real_fault as irf  # noqa: E402

DEFAULT_SCENARIOS = [
    "db_outage",
    "dns_outage",
    "cache_outage",
    "network_partition",
    "web_outage",
    "network_latency",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Thu thập nhiều vòng cảnh báo thật từ Docker Lab")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--duration", type=int, default=35, help="Giây giữ mỗi lỗi")
    parser.add_argument("--cooldown", type=int, default=25, help="Giây nghỉ giữa 2 lỗi")
    parser.add_argument("--pause", type=int, default=60, help="Giây nghỉ giữa 2 vòng để cảnh báo cũ tự giải quyết")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("results/real_runs"))
    parser.add_argument("--scenarios", nargs="*", default=DEFAULT_SCENARIOS)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    start_idx = len([p for p in args.out.glob("round_*") if p.is_dir()]) + 1

    for k in range(args.rounds):
        rid = start_idx + k
        order = list(args.scenarios)
        random.Random(args.seed + rid).shuffle(order)
        print("=" * 72)
        print(f"  VÒNG {rid} ({k + 1}/{args.rounds}) — thứ tự: {' -> '.join(order)}")
        print("=" * 72)

        irf.restore_all()
        irf.run_suite(order, duration=args.duration, cooldown=args.cooldown, clear_first=True)
        time.sleep(15)  # chờ Alertmanager gửi nốt cảnh báo cuối

        round_dir = args.out / f"round_{rid:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        src_alerts = Path("results/live_alerts.json")
        src_gt = irf.GROUND_TRUTH_FILE
        if not src_alerts.exists() or not src_gt.exists():
            print(f"[ERROR] Vòng {rid}: thiếu live_alerts.json hoặc live_ground_truth.json — bỏ qua.")
            continue
        shutil.copy(src_alerts, round_dir / "alerts.json")
        shutil.copy(src_gt, round_dir / "ground_truth.json")
        n = len(json.loads((round_dir / "alerts.json").read_text(encoding="utf-8")))
        print(f"[OK] Vòng {rid}: lưu {n} cảnh báo thật vào {round_dir}")

        irf.restore_all()
        if k < args.rounds - 1:
            print(f"    Nghỉ {args.pause}s trước vòng kế tiếp...")
            time.sleep(args.pause)

    print("\n[DONE] Hoàn tất thu thập. Chạy tiếp: python scripts/evaluate_real_rounds.py")


if __name__ == "__main__":
    main()
