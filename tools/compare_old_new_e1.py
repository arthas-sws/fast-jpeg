from __future__ import annotations

from pathlib import Path
import csv
from statistics import mean

old_root = Path(r"d:\jpeg\fast-jpeg\outputs\t_screen3_sweep_0p5_1p2_w2\runs\t_e1.0")
new_rows = Path(r"d:\jpeg\fast-jpeg\outputs\t_3img_q20_e1_axis_compare\rows_all.csv")

imgs = ["001", "002", "012"]
qs = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]


def read_one(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f), None)
    if row is None:
        raise RuntimeError(f"empty csv: {path}")
    return row


def agg(rows: list[dict]) -> dict[str, float]:
    return {
        "n": float(len(rows)),
        "avg_dBPP_vs_J": mean([x["dBPP_vs_J"] for x in rows]),
        "avg_dPSNR_Y_vs_J": mean([x["dPSNR_Y_vs_J"] for x in rows]),
        "avg_dPSNR_RGB_vs_J": mean([x["dPSNR_RGB_vs_J"] for x in rows]),
        "avg_decision_ratio": mean([x["decision_ratio"] for x in rows]),
    }


old: list[dict] = []
for q in qs:
    for img in imgs:
        pred_p = old_root / f"q{q:03d}" / img / "pred_dct" / "metrics.csv"
        base_p = old_root / f"q{q:03d}" / img / "baseline_dct" / "metrics.csv"
        rp = read_one(pred_p)
        rb = read_one(base_p)
        h = float(rp.get("mode_h_count") or rp.get("final_mode_h_count") or 0.0)
        v = float(rp.get("mode_v_count") or rp.get("final_mode_v_count") or 0.0)
        n = float(rp.get("mode_none_count") or rp.get("final_mode_none_count") or 0.0)
        tot = max(h + v + n, 1.0)
        old.append(
            {
                "image": f"{img}.png",
                "quality": q,
                "dBPP_vs_J": float(rp["bpp"]) - float(rb["bpp"]),
                "dPSNR_Y_vs_J": float(rp["psnr_y"]) - float(rb["psnr_y"]),
                "dPSNR_RGB_vs_J": float(rp["psnr_rgb"]) - float(rb["psnr_rgb"]),
                "decision_ratio": float((h + v) / tot),
            }
        )

new: list[dict] = []
with new_rows.open("r", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        new.append(
            {
                "image": r["image"],
                "quality": int(r["quality"]),
                "axis_mixed": int(r["axis_mixed"]),
                "dBPP_vs_J": float(r["dBPP_vs_J"]),
                "dPSNR_Y_vs_J": float(r["dPSNR_Y_vs_J"]),
                "dPSNR_RGB_vs_J": float(r["dPSNR_RGB_vs_J"]),
                "decision_ratio": float(r["decision_ratio"]),
            }
        )

hq = {90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100}

old_all = agg(old)
old_hq = agg([x for x in old if x["quality"] in hq])
new0_all = agg([x for x in new if x["axis_mixed"] == 0])
new1_all = agg([x for x in new if x["axis_mixed"] == 1])
new0_hq = agg([x for x in new if x["axis_mixed"] == 0 and x["quality"] in hq])
new1_hq = agg([x for x in new if x["axis_mixed"] == 1 and x["quality"] in hq])

print("[ALL] old_prechange", old_all)
print("[ALL] new_axis0", new0_all)
print("[ALL] new_axis1", new1_all)
print("[HQ90_100] old_prechange", old_hq)
print("[HQ90_100] new_axis0", new0_hq)
print("[HQ90_100] new_axis1", new1_hq)

for tag, t in (("axis0-old", new0_all), ("axis1-old", new1_all)):
    print(
        f"[DELTA_ALL] {tag}",
        {
            "d_dBPP_vs_J": t["avg_dBPP_vs_J"] - old_all["avg_dBPP_vs_J"],
            "d_dPSNR_Y_vs_J": t["avg_dPSNR_Y_vs_J"] - old_all["avg_dPSNR_Y_vs_J"],
            "d_dPSNR_RGB_vs_J": t["avg_dPSNR_RGB_vs_J"] - old_all["avg_dPSNR_RGB_vs_J"],
            "d_decision_ratio": t["avg_decision_ratio"] - old_all["avg_decision_ratio"],
        },
    )

for tag, t in (("axis0-old", new0_hq), ("axis1-old", new1_hq)):
    print(
        f"[DELTA_HQ90_100] {tag}",
        {
            "d_dBPP_vs_J": t["avg_dBPP_vs_J"] - old_hq["avg_dBPP_vs_J"],
            "d_dPSNR_Y_vs_J": t["avg_dPSNR_Y_vs_J"] - old_hq["avg_dPSNR_Y_vs_J"],
            "d_dPSNR_RGB_vs_J": t["avg_dPSNR_RGB_vs_J"] - old_hq["avg_dPSNR_RGB_vs_J"],
            "d_decision_ratio": t["avg_decision_ratio"] - old_hq["avg_decision_ratio"],
        },
    )

print(
    "[NEW_AXIS1_MINUS_AXIS0_ALL]",
    {
        "d_dBPP_vs_J": new1_all["avg_dBPP_vs_J"] - new0_all["avg_dBPP_vs_J"],
        "d_dPSNR_Y_vs_J": new1_all["avg_dPSNR_Y_vs_J"] - new0_all["avg_dPSNR_Y_vs_J"],
        "d_dPSNR_RGB_vs_J": new1_all["avg_dPSNR_RGB_vs_J"] - new0_all["avg_dPSNR_RGB_vs_J"],
        "d_decision_ratio": new1_all["avg_decision_ratio"] - new0_all["avg_decision_ratio"],
    },
)
