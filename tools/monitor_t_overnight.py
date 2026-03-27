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
    ap = argparse.ArgumentParser("Monitor overnight T tasks.")
    ap.add_argument("--out_root", default="outputs/t_overnight")
    ap.add_argument("--num_workers", type=int, default=3)
    ap.add_argument("--interval_sec", type=int, default=10)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    status_dir = out_root / "status"

    print("[MON] watching", status_dir)
    while True:
        master = read_json(status_dir / "master.json")
        workers = [read_json(status_dir / f"worker_{i}.json") for i in range(args.num_workers)]

        print("\n" + "=" * 86)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "T overnight monitor")
        if master is None:
            print("master: waiting")
        else:
            print(
                "master:",
                master.get("stage", "?"),
                f"{master.get('done', 0)}/{master.get('total', 0)}",
                master.get("note", ""),
            )

        done_sum = 0
        total_sum = 0
        active = 0
        for i, w in enumerate(workers):
            if w is None:
                print(f"worker[{i}]: waiting")
                continue
            done = int(w.get("done", 0))
            total = int(w.get("total", 0))
            ppm = float(w.get("points_per_min", 0.0))
            eta = float(w.get("eta_min", 0.0))
            stage = str(w.get("stage", "?"))
            print(f"worker[{i}]: {done}/{total} ppm={ppm:.2f} eta={fmt_eta(eta)} stage={stage}")
            done_sum += done
            total_sum += total
            if stage != "done":
                active += 1

        if total_sum > 0:
            ratio = done_sum / total_sum
            print(f"global workers progress: {done_sum}/{total_sum} ({ratio:.1%})")
        else:
            print("global workers progress: waiting")

        if master is not None and str(master.get("stage", "")).endswith("done") and active == 0:
            print("[MON] all done")
            break

        time.sleep(max(2, int(args.interval_sec)))


if __name__ == "__main__":
    main()
