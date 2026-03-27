import csv
from collections import defaultdict
from pathlib import Path

OUT_ROOT = Path("outputs/blk_diag")
IMAGE_ID = "012"
QS = [90, 95, 100]
METHODS = [
    "baseline",
    "bright_proxy_fallback",
    "bright_proxy_flat_only",
    "bright_proxy_ref_select",
]


def load_rows(image_id: str, method: str, q: int) -> list[dict]:
    p = OUT_ROOT / image_id / method / f"q{q:03d}" / "block_stats.csv"
    if not p.exists():
        raise FileNotFoundError(f"missing {p}")
    with p.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r)


def is_bright_proxy(row: dict) -> bool:
    pm = row.get("proxy_mean", "")
    if pm == "" or pm is None:
        return False
    try:
        return float(pm) > 192.0
    except Exception:
        return False


def audit_triggers(rows: list[dict]) -> dict:
    total = len(rows)
    bright_proxy_count = 0
    bright_proxy_hv = 0
    fallback_count = 0
    flat_reject_count = 0
    ref_select_count = 0
    pred_variant_counts = defaultdict(int)

    for r in rows:
        if is_bright_proxy(r):
            bright_proxy_count += 1
            if int(r["final_mode"]) in (1, 2):
                bright_proxy_hv += 1
        pv = str(r.get("pred_mode_variant", ""))
        pred_variant_counts[pv] += 1
        if pv == "proxy_fallback":
            fallback_count += 1
        if pv == "proxy_flat_reject":
            flat_reject_count += 1
        if pv.startswith("ref_"):
            ref_select_count += 1

    return {
        "total_blocks": total,
        "bright_proxy_count": bright_proxy_count,
        "bright_proxy_hv_count": bright_proxy_hv,
        "proxy_fallback_count": fallback_count,
        "proxy_flat_reject_count": flat_reject_count,
        "proxy_ref_select_count": ref_select_count,
        "pred_variant_counts": dict(pred_variant_counts),
    }


def diff_blocks(base_rows: list[dict], cur_rows: list[dict]) -> list[dict]:
    # Build index by (block_x, block_y)
    base = {}
    for r in base_rows:
        key = (int(r["block_x"]), int(r["block_y"]))
        base[key] = r
    diffs = []
    for r in cur_rows:
        key = (int(r["block_x"]), int(r["block_y"]))
        b = base.get(key)
        if b is None:
            continue
        # Decide if "special" or different
        special = False
        if is_bright_proxy(r):
            special = True
        pv = str(r.get("pred_mode_variant", ""))
        if pv and pv != "base":
            special = True
        # Compare core fields
        fields = [
            "final_mode",
            "pred_energy",
            "gain_ratio",
            "quant_nonzero_count",
            "recon_error",
        ]
        different = False
        for f in fields:
            if str(r[f]) != str(b[f]):
                different = True
                break
        if special or different:
            diffs.append({
                "block_x": key[0],
                "block_y": key[1],
                "pred_mode_variant": pv,
                "bright_proxy": 1 if is_bright_proxy(r) else 0,
                "final_mode_base": b["final_mode"],
                "final_mode_cur": r["final_mode"],
                "pred_energy_base": b["pred_energy"],
                "pred_energy_cur": r["pred_energy"],
                "gain_ratio_base": b["gain_ratio"],
                "gain_ratio_cur": r["gain_ratio"],
                "quant_nonzero_base": b["quant_nonzero_count"],
                "quant_nonzero_cur": r["quant_nonzero_count"],
                "recon_error_base": b["recon_error"],
                "recon_error_cur": r["recon_error"],
            })
    return diffs


def main():
    out_dir = OUT_ROOT / IMAGE_ID / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Trigger audit CSV
    trigger_rows = []
    for q in QS:
        for method in METHODS:
            rows = load_rows(IMAGE_ID, method, q)
            info = audit_triggers(rows)
            row = {
                "image_id": IMAGE_ID,
                "method": method,
                "q": q,
                "total_blocks": info["total_blocks"],
                "bright_proxy_count": info["bright_proxy_count"],
                "bright_proxy_hv_count": info["bright_proxy_hv_count"],
                "proxy_fallback_count": info["proxy_fallback_count"],
                "proxy_flat_reject_count": info["proxy_flat_reject_count"],
                "proxy_ref_select_count": info["proxy_ref_select_count"],
                "pred_variant_counts": info["pred_variant_counts"],
            }
            trigger_rows.append(row)

    trigger_csv = out_dir / "trigger_audit_012.csv"
    with trigger_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trigger_rows[0].keys()))
        w.writeheader()
        w.writerows(trigger_rows)

    # Special diff CSVs per method
    base_rows_by_q = {q: load_rows(IMAGE_ID, "baseline", q) for q in QS}
    diff_csvs = []
    for method in METHODS:
        if method == "baseline":
            continue
        all_diffs = []
        for q in QS:
            diffs = diff_blocks(base_rows_by_q[q], load_rows(IMAGE_ID, method, q))
            for d in diffs:
                d["image_id"] = IMAGE_ID
                d["method"] = method
                d["q"] = q
            all_diffs.extend(diffs)
        out_path = out_dir / f"special_blocks_diff_{method}.csv"
        diff_csvs.append(out_path)
        if all_diffs:
            with out_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(all_diffs[0].keys()))
                w.writeheader()
                w.writerows(all_diffs)
        else:
            # Write empty with header
            with out_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "image_id","method","q","block_x","block_y","pred_mode_variant","bright_proxy",
                    "final_mode_base","final_mode_cur","pred_energy_base","pred_energy_cur",
                    "gain_ratio_base","gain_ratio_cur","quant_nonzero_base","quant_nonzero_cur",
                    "recon_error_base","recon_error_cur",
                ])
                w.writeheader()

    # Equivalence reason txt
    reason_path = out_dir / "equivalence_reason.txt"
    with reason_path.open("w", encoding="utf-8") as f:
        f.write("Equivalence reasoning for image 012 across methods\n")
        f.write("--------------------------------------------------\n")
        for q in QS:
            f.write(f"Q={q}\n")
            for method in METHODS:
                rows = load_rows(IMAGE_ID, method, q)
                info = audit_triggers(rows)
                f.write(
                    f"  {method}: bright_proxy={info['bright_proxy_count']} "
                    f"(hv={info['bright_proxy_hv_count']}), "
                    f"fallback={info['proxy_fallback_count']}, "
                    f"flat_reject={info['proxy_flat_reject_count']}, "
                    f"ref_select={info['proxy_ref_select_count']}, "
                    f"pred_variants={info['pred_variant_counts']}\n"
                )
            f.write("\n")
        f.write("If bright_proxy_count is 0 for all methods, all special branches are inactive, and\n")
        f.write("pred/residual/quant/recon will match baseline exactly.\n")

    # Method dispatch audit txt
    dispatch_path = out_dir / "method_dispatch_audit.txt"
    with dispatch_path.open("w", encoding="utf-8") as f:
        f.write("Method dispatch audit for image 012\n")
        f.write("-----------------------------------\n")
        for q in QS:
            for method in METHODS:
                p = OUT_ROOT / IMAGE_ID / method / f"q{q:03d}" / "block_stats.csv"
                exists = p.exists()
                f.write(f"Q={q:03d} method={method} block_stats_exists={exists} path={p}\n")
        f.write("\n")
        f.write("Each method has its own output directory and CSV. Presence indicates method dispatch executed.\n")

    print(f"[OK] trigger_audit={trigger_csv}")
    for p in diff_csvs:
        print(f"[OK] diff_csv={p}")
    print(f"[OK] reason_txt={reason_path}")
    print(f"[OK] dispatch_txt={dispatch_path}")


if __name__ == "__main__":
    main()
