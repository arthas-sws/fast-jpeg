from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def fmt_eta(mins: float | None) -> str:
    if mins is None:
        return "NA"
    if mins < 0:
        mins = 0.0
    h = int(mins // 60)
    m = int(mins % 60)
    return f"{h:02d}:{m:02d}"


def main() -> None:
    ap = argparse.ArgumentParser("Monitor screentest 3-threshold x 20Q run.")
    ap.add_argument("--out_root", default="outputs/t_screentest_3thr_20q")
    ap.add_argument("--interval_sec", type=int, default=10)
    args = ap.parse_args()

    status_path = Path(args.out_root) / "status" / "progress.json"
    print("[MON] watching", status_path)

    while True:
        s = read_json(status_path)
        print("\n" + "=" * 90)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "screentest 3thr x 20Q monitor")
        if s is None:
            print("status: waiting")
        else:
            stage = str(s.get("stage", "?"))
            done_all = int(s.get("done_all", 0))
            total_all = int(s.get("total_all", 0))
            done_pred = int(s.get("done_pred", 0))
            total_pred = int(s.get("total_pred", 0))
            ppm_all = float(s.get("points_per_min_all", 0.0))
            ppm_pred = float(s.get("points_per_min_pred", 0.0))
            eta_all = s.get("eta_min_all", None)
            eta_pred = s.get("eta_min_pred", None)
            note = str(s.get("note", ""))

            ratio_all = (done_all / total_all) if total_all > 0 else 0.0
            ratio_pred = (done_pred / total_pred) if total_pred > 0 else 0.0

            print(f"stage={stage}")
            print(f"all-progress={done_all}/{total_all} ({ratio_all:.1%})")
            print(f"pred-progress={done_pred}/{total_pred} ({ratio_pred:.1%})")
            print(f"speed-all={ppm_all:.2f} points/min, eta-all={fmt_eta(eta_all if isinstance(eta_all, (int, float)) else None)}")
            print(f"speed-pred={ppm_pred:.2f} points/min, eta-pred={fmt_eta(eta_pred if isinstance(eta_pred, (int, float)) else None)}")
            print(f"current={note}")

            if stage in {"done", "failed"}:
                print("[MON] finished")
                break

        time.sleep(max(2, int(args.interval_sec)))


if __name__ == "__main__":
    main()
