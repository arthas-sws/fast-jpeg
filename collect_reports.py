# collect_reports.py
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

def safe_read_text(p: Path) -> Optional[str]:
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        try:
            return p.read_text(encoding="utf-8-sig")
        except Exception:
            return None

def load_json(p: Path) -> Optional[dict]:
    txt = safe_read_text(p)
    if not txt:
        return None
    try:
        return json.loads(txt)
    except Exception:
        return None

def find_summary_tables(dir_path: Path) -> List[Path]:
    """
    Find summary_table.csv in common places:
    - <dir>/report/summary_table.csv
    - <dir>/summary_table.csv
    - <dir>/**/summary_table.csv (limited depth by walk)
    """
    hits = []
    # direct common paths
    for cand in [dir_path / "report" / "summary_table.csv", dir_path / "summary_table.csv"]:
        if cand.exists():
            hits.append(cand)

    # walk a bit (full walk is OK too, but can be large)
    for root, _, files in os.walk(dir_path):
        if "summary_table.csv" in files:
            hits.append(Path(root) / "summary_table.csv")
    # unique
    uniq = []
    seen = set()
    for p in hits:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq

def sniff_meta_near(table_path: Path) -> Dict[str, str]:
    """
    Try to find nearby meta info (runs_dir/_study_meta.json etc.)
    """
    meta = {}
    # look upward a few levels for _study_meta.json
    cur = table_path.parent
    for _ in range(4):
        cand = cur / "_study_meta.json"
        if cand.exists():
            j = load_json(cand)
            if j:
                meta["study_meta_path"] = str(cand)
                for k in ["bench_root", "kernels_dir", "runs_dir", "quality", "adaptive_huffman", "created_at"]:
                    if k in j:
                        meta[f"study_{k}"] = str(j[k])
            break
        cur = cur.parent

    # also try to find a sibling "runs" folder and count run dirs
    for up in [table_path.parent, table_path.parent.parent]:
        runs_dir = up / "runs"
        if runs_dir.exists() and runs_dir.is_dir():
            meta["runs_dir_guess"] = str(runs_dir)
            break

    return meta

def read_csv_rows(p: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Robust CSV reader for mixed encodings (utf-8/utf-8-sig/gbk/cp1252...).
    """
    encodings = ["utf-8-sig", "utf-8", "gbk", "cp1252"]
    last_err = None

    for enc in encodings:
        try:
            with p.open("r", encoding=enc, errors="strict", newline="") as f:
                reader = csv.DictReader(f)
                rows = [dict(r) for r in reader]
                fields = reader.fieldnames or []
            return fields, rows
        except UnicodeDecodeError as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue

    # Final fallback: replace undecodable bytes so we never crash
    with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
        fields = reader.fieldnames or []
    return fields, rows

def main():
    ap = argparse.ArgumentParser("Collect summary_table.csv under a root directory into one merged CSV.")
    ap.add_argument("--root", required=True, help="Root directory to traverse (e.g., outputs/).")
    ap.add_argument("--out", required=True, help="Output merged CSV path.")
    ap.add_argument("--include_rows", action="store_true",
                    help="If set, include every row from each summary_table.csv (can be large). "
                         "Otherwise include only a compact per-table summary (recommended).")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    tables = find_summary_tables(root)
    if not tables:
        raise SystemExit(f"No summary_table.csv found under: {root}")

    merged_rows: List[Dict[str, str]] = []
    merged_fields = set()

    for t in tables:
        meta = sniff_meta_near(t)
        fields, rows = read_csv_rows(t)

        if args.include_rows:
            # include all rows (each run configuration row)
            for r in rows:
                rr = {}
                rr.update(meta)
                rr["summary_table_path"] = str(t)
                rr["summary_table_dir"] = str(t.parent)
                rr.update(r)
                merged_rows.append(rr)
                merged_fields.update(rr.keys())
        else:
            # compact: one row per table, with a few key metrics if present
            rr = {}
            rr.update(meta)
            rr["summary_table_path"] = str(t)
            rr["n_rows_in_table"] = str(len(rows))

            # try to extract best/worst auto vs baseline if possible
            # Common columns in your pipeline
            # run_type: baseline/auto, mean_bpp, mean_psnr_rgb, mean_psnr_y, mean_edge_psnr_y, mean_psnr_y_edges, delta_bpp...
            def to_float(x: str) -> Optional[float]:
                try:
                    return float(x)
                except Exception:
                    return None

            baseline = [r for r in rows if (r.get("run_type") == "baseline" or r.get("run_name","").startswith("baseline"))]
            autos = [r for r in rows if r.get("run_type") == "auto" or r.get("run_name","").startswith("auto")]

            def pick_min(rows_: List[Dict[str,str]], key: str) -> Optional[Dict[str,str]]:
                best = None
                bestv = None
                for r in rows_:
                    v = to_float(r.get(key,""))
                    if v is None:
                        continue
                    if best is None or v < bestv:
                        best, bestv = r, v
                return best

            def pick_max(rows_: List[Dict[str,str]], key: str) -> Optional[Dict[str,str]]:
                best = None
                bestv = None
                for r in rows_:
                    v = to_float(r.get(key,""))
                    if v is None:
                        continue
                    if best is None or v > bestv:
                        best, bestv = r, v
                return best

            # baseline metrics (first baseline row)
            if baseline:
                b = baseline[0]
                for k in ["mean_bpp","mean_psnr_rgb","mean_psnr_y","mean_edge_psnr_y","mean_psnr_y_edges","mean_total_ms"]:
                    if k in b:
                        rr[f"baseline_{k}"] = b.get(k,"")

            # best auto by lowest mean_bpp
            best_bpp = pick_min(autos, "mean_bpp") if autos else None
            if best_bpp:
                rr["best_auto_by_bpp_run_name"] = best_bpp.get("run_name","")
                for k in ["mean_bpp","mean_psnr_rgb","mean_psnr_y","mean_edge_psnr_y","mean_psnr_y_edges","mean_total_ms",
                          "mean_mode_dct_pct","mean_mode_h_pct","mean_mode_v_pct","delta_bpp","delta_psnr_rgb"]:
                    if k in best_bpp:
                        rr[f"best_auto_{k}"] = best_bpp.get(k,"")

            # best auto by highest mean_psnr_rgb
            best_psnr = pick_max(autos, "mean_psnr_rgb") if autos else None
            if best_psnr:
                rr["best_auto_by_psnr_run_name"] = best_psnr.get("run_name","")
                for k in ["mean_bpp","mean_psnr_rgb","mean_psnr_y","mean_edge_psnr_y","mean_psnr_y_edges","mean_total_ms",
                          "mean_mode_dct_pct","mean_mode_h_pct","mean_mode_v_pct","delta_bpp","delta_psnr_rgb"]:
                    if k in best_psnr:
                        rr[f"best_psnr_auto_{k}"] = best_psnr.get(k,"")

            merged_rows.append(rr)
            merged_fields.update(rr.keys())

    # write merged
    field_list = sorted(merged_fields)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=field_list)
        w.writeheader()
        for r in merged_rows:
            w.writerow({k: r.get(k, "") for k in field_list})

    print(f"[OK] Found {len(tables)} summary_table.csv files under {root}")
    print(f"[OK] Wrote merged CSV: {out}")

if __name__ == "__main__":
    main()