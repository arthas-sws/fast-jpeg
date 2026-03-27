from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def f(x: str) -> float:
    return float(x)


def i(x: str) -> int:
    return int(float(x))


def aggregate_by_threshold(rows: list[dict]) -> list[dict]:
    acc: dict[float, dict[str, float]] = {}
    cnt: dict[float, int] = {}
    for r in rows:
        e = f(r["sobel_energy_min"])
        cnt[e] = cnt.get(e, 0) + 1
        a = acc.setdefault(
            e,
            {
                "mean_dBPP_vs_J": 0.0,
                "mean_dPSNR_Y_vs_J": 0.0,
                "mean_dPSNR_RGB_vs_J": 0.0,
                "mean_decision_ratio": 0.0,
                "max_mismatch": 0.0,
            },
        )
        a["mean_dBPP_vs_J"] += f(r["dBPP_vs_J"])
        a["mean_dPSNR_Y_vs_J"] += f(r["dPSNR_Y_vs_J"])
        a["mean_dPSNR_RGB_vs_J"] += f(r["dPSNR_RGB_vs_J"])
        a["mean_decision_ratio"] += f(r["decision_ratio"])
        a["max_mismatch"] = max(a["max_mismatch"], f(r.get("final_mode_mismatch_rate") or "0"))

    out = []
    for e in sorted(acc.keys()):
        n = float(cnt[e])
        a = acc[e]
        out.append(
            {
                "sobel_energy_min": e,
                "samples": int(n),
                "mean_dBPP_vs_J": a["mean_dBPP_vs_J"] / n,
                "mean_dPSNR_Y_vs_J": a["mean_dPSNR_Y_vs_J"] / n,
                "mean_dPSNR_RGB_vs_J": a["mean_dPSNR_RGB_vs_J"] / n,
                "mean_decision_ratio": a["mean_decision_ratio"] / n,
                "max_mismatch": a["max_mismatch"],
            }
        )
    return out


def aggregate_by_quality_threshold(rows: list[dict]) -> list[dict]:
    acc: dict[tuple[int, float], dict[str, float]] = {}
    cnt: dict[tuple[int, float], int] = {}
    for r in rows:
        q = i(r["quality"])
        e = f(r["sobel_energy_min"])
        key = (q, e)
        cnt[key] = cnt.get(key, 0) + 1
        a = acc.setdefault(key, {"mean_dBPP_vs_J": 0.0, "mean_dPSNR_Y_vs_J": 0.0, "mean_decision_ratio": 0.0})
        a["mean_dBPP_vs_J"] += f(r["dBPP_vs_J"])
        a["mean_dPSNR_Y_vs_J"] += f(r["dPSNR_Y_vs_J"])
        a["mean_decision_ratio"] += f(r["decision_ratio"])

    out = []
    for (q, e), a in sorted(acc.items(), key=lambda x: (x[0][0], x[0][1])):
        n = float(cnt[(q, e)])
        out.append(
            {
                "quality": q,
                "sobel_energy_min": e,
                "samples": int(n),
                "mean_dBPP_vs_J": a["mean_dBPP_vs_J"] / n,
                "mean_dPSNR_Y_vs_J": a["mean_dPSNR_Y_vs_J"] / n,
                "mean_decision_ratio": a["mean_decision_ratio"] / n,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser("Merge 4 shard outputs from screen3 sweep.")
    ap.add_argument("--out_root", default="outputs/t_screen3_sweep_0p5_1p2_merged")
    ap.add_argument(
        "--shard_roots",
        default=",".join(
            [
                "outputs/t_screen3_sweep_0p5_1p2_w0",
                "outputs/t_screen3_sweep_0p5_1p2_w1",
                "outputs/t_screen3_sweep_0p5_1p2_w2",
                "outputs/t_screen3_sweep_0p5_1p2_w3",
            ]
        ),
        help="Comma-separated list of shard output roots.",
    )
    args = ap.parse_args()

    shard_roots = [Path(x.strip()) for x in str(args.shard_roots).split(",") if x.strip()]

    all_rows: list[dict] = []
    for s in shard_roots:
        p = s / "rows_all.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing shard file: {p}")
        all_rows.extend(read_rows(p))

    if not all_rows:
        raise RuntimeError("No rows loaded from shards")

    # sort for readability
    all_rows = sorted(all_rows, key=lambda r: (r["image"], int(float(r["quality"])), float(r["sobel_energy_min"])))

    out_root = Path(args.out_root)
    write_rows(out_root / "rows_all.csv", all_rows, list(all_rows[0].keys()))

    s1 = aggregate_by_threshold(all_rows)
    write_rows(out_root / "summary_by_threshold.csv", s1, list(s1[0].keys()))

    s2 = aggregate_by_quality_threshold(all_rows)
    write_rows(out_root / "summary_by_quality_threshold.csv", s2, list(s2[0].keys()))

    print("merged_rows", len(all_rows))
    print("out_rows", out_root / "rows_all.csv")
    print("out_summary_threshold", out_root / "summary_by_threshold.csv")
    print("out_summary_quality_threshold", out_root / "summary_by_quality_threshold.csv")


if __name__ == "__main__":
    main()
