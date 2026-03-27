from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def fmt_eta(v: float | None) -> str:
    if v is None:
        return "NA"
    return f"{v:.1f}m"


def print_snapshot(data: dict) -> None:
    g = data.get("global", {})
    print("=" * 72)
    print(f"timestamp: {data.get('timestamp', 'NA')}")
    print(
        "global: "
        f"{g.get('done', 0)}/{g.get('total', 0)} "
        f"failed={g.get('failed', 0)} "
        f"rate={g.get('points_per_min', 0.0):.2f} pts/min "
        f"eta={fmt_eta(g.get('eta_minutes'))}"
    )
    eta_ts = g.get("eta_timestamp", None)
    if eta_ts:
        print(f"eta_timestamp: {eta_ts}")

    print("by_method:")
    by = data.get("by_method", {})
    for k in sorted(by.keys()):
        v = by[k]
        done = int(v.get("done", 0))
        total = int(v.get("total", 0))
        pct = (100.0 * done / total) if total > 0 else 0.0
        print(f"  {k}: {done}/{total} ({pct:.1f}%)")


def main() -> None:
    ap = argparse.ArgumentParser("Monitor progress.json and display ETA/completion by method.")
    ap.add_argument("--progress", default="outputs/screentest_multiq/progress.json")
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    path = Path(args.progress)
    if not path.exists():
        raise SystemExit(f"progress file not found: {path}")

    while True:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            print_snapshot(data)
        except Exception as ex:
            print(f"[WARN] failed to parse progress file: {ex}")

        if args.once:
            return
        time.sleep(max(float(args.interval), 1.0))


if __name__ == "__main__":
    main()
