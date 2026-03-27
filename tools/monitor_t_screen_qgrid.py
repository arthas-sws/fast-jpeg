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
    ap = argparse.ArgumentParser("Monitor screen.jpg T q-grid sweep progress.")
    ap.add_argument("--out_root", default="outputs/t_screen_qgrid")
    ap.add_argument("--interval_sec", type=int, default=10)
    args = ap.parse_args()

    status_path = Path(args.out_root) / "status" / "progress.json"
    print("[MON] watching", status_path)

    while True:
        s = read_json(status_path)
        print("\n" + "=" * 80)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "screen q-grid monitor")
        if s is None:
            print("status: waiting")
        else:
            done = int(s.get("done", 0))
            total = int(s.get("total", 0))
            ppm = float(s.get("points_per_min", 0.0))
            eta = s.get("eta_min", None)
            note = str(s.get("note", ""))
            stage = str(s.get("stage", "?"))
            ratio = (done / total) if total > 0 else 0.0
            print(f"stage={stage}")
            print(f"progress={done}/{total} ({ratio:.1%})")
            print(f"speed={ppm:.2f} points/min")
            print(f"eta={fmt_eta(eta if isinstance(eta, (int, float)) else None)}")
            print(f"current={note}")

            if stage in {"done", "failed"}:
                print("[MON] finished")
                break

        time.sleep(max(2, int(args.interval_sec)))


if __name__ == "__main__":
    main()
