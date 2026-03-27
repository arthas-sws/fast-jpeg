from __future__ import annotations

import csv
import itertools
import subprocess
import sys
from pathlib import Path
from statistics import mean


QUALITIES = [90, 95, 100]
ENERGY_GRID = [3.3, 3.4, 3.5]
RATIO_GRID = [1.54, 1.56, 1.58]
MARGIN_GRID = [0.13, 0.14, 0.15]
COV_EPS = 1e-3

IMAGE = Path("test-img/screen.jpg")
OUT_ROOT = Path("outputs/s_local_27")

ROWS_CSV = OUT_ROOT / "local_27_rows.csv"
SUMMARY_CSV = OUT_ROOT / "local_27_summary.csv"
PARETO_CSV = OUT_ROOT / "local_27_pareto.csv"


def _read_csv_one(path: Path) -> dict:
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def _f(row: dict, key: str, default: float = 0.0) -> float:
    v = row.get(key, "")
    if v is None or v == "":
        return float(default)
    return float(v)


def _i(row: dict, key: str, default: int = 0) -> int:
    v = row.get(key, "")
    if v is None or v == "":
        return int(default)
    return int(float(v))


def _tag(e: float, r: float, m: float) -> str:
    return f"e{e:.1f}_r{r:.2f}_m{m:.2f}"


def _run_if_needed(
    python_exe: str,
    image: Path,
    quality: int,
    runs_dir: Path,
    *,
    mode: str,
    e: float | None = None,
    r: float | None = None,
    m: float | None = None,
) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    if mode == "JPEG_STD":
        metrics = runs_dir / "baseline_dct" / "metrics.csv"
        if metrics.exists():
            return metrics
        cmd = [
            python_exe,
            "bench_run_single.py",
            "--image",
            str(image),
            "--runs_dir",
            str(runs_dir),
            "--quality",
            str(quality),
            "--predict_mode",
            "off",
            "--save_first_n",
            "0",
        ]
    elif mode == "C":
        metrics = runs_dir / "pred_dct" / "metrics.csv"
        if metrics.exists():
            return metrics
        cmd = [
            python_exe,
            "bench_run_single.py",
            "--image",
            str(image),
            "--runs_dir",
            str(runs_dir),
            "--quality",
            str(quality),
            "--predict_mode",
            "on",
            "--pred_variant",
            "hvn_det_nostream",
            "--hvn_transform_experiment",
            "C",
            "--hvn_t_h_path",
            "outputs/T_mode_h.npy",
            "--hvn_t_v_path",
            "outputs/T_mode_v.npy",
            "--save_first_n",
            "0",
        ]
    elif mode == "S":
        assert e is not None and r is not None and m is not None
        metrics = runs_dir / "pred_dct" / "metrics.csv"
        if metrics.exists():
            return metrics
        cmd = [
            python_exe,
            "bench_run_single.py",
            "--image",
            str(image),
            "--runs_dir",
            str(runs_dir),
            "--quality",
            str(quality),
            "--predict_mode",
            "on",
            "--pred_variant",
            "hvn_det_nostream",
            "--hvn_transform_experiment",
            "S",
            "--hvn_sobel_energy_min",
            str(e),
            "--hvn_sobel_ratio_th",
            str(r),
            "--hvn_sobel_margin_th",
            str(m),
            "--hvn_cov_eps",
            str(COV_EPS),
            "--save_first_n",
            "0",
        ]
    else:
        raise ValueError(mode)

    subprocess.run(cmd, check=True)
    return metrics


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _build_rows(python_exe: str) -> list[dict]:
    refs: dict[tuple[str, int], dict] = {}
    for q in QUALITIES:
        refs[("JPEG_STD", q)] = _read_csv_one(
            _run_if_needed(
                python_exe,
                IMAGE,
                q,
                OUT_ROOT / "phase_a_refs" / "jpeg_std" / f"q{q}",
                mode="JPEG_STD",
            )
        )
        refs[("C", q)] = _read_csv_one(
            _run_if_needed(
                python_exe,
                IMAGE,
                q,
                OUT_ROOT / "phase_a_refs" / "scheme_c" / f"q{q}",
                mode="C",
            )
        )

    rows: list[dict] = []
    for e, r, m in itertools.product(ENERGY_GRID, RATIO_GRID, MARGIN_GRID):
        tag = _tag(e, r, m)
        for q in QUALITIES:
            s = _read_csv_one(
                _run_if_needed(
                    python_exe,
                    IMAGE,
                    q,
                    OUT_ROOT / "phase_b_local" / tag / f"q{q}",
                    mode="S",
                    e=e,
                    r=r,
                    m=m,
                )
            )
            j = refs[("JPEG_STD", q)]
            c = refs[("C", q)]

            h = _i(s, "h_block_count")
            v = _i(s, "v_block_count")
            n = _i(s, "none_block_count")
            total = h + v + n
            if total <= 0:
                total = 4096

            success = _i(s, "adaptive_kernel_success_block_count")
            ch = _i(s, "consensus_h_block_count")
            cv = _i(s, "consensus_v_block_count")

            rows.append(
                {
                    "image": str(IMAGE),
                    "quality": q,
                    "param_tag": tag,
                    "sobel_energy_min": e,
                    "sobel_ratio_th": r,
                    "sobel_margin_th": m,
                    "cov_eps": COV_EPS,
                    "bpp": _f(s, "bpp"),
                    "psnr_y": _f(s, "psnr_y"),
                    "psnr_rgb": _f(s, "psnr_rgb"),
                    "enc_ms": _f(s, "enc_ms"),
                    "dec_ms": _f(s, "dec_ms"),
                    "sobel_h_candidate_block_count": _i(s, "sobel_h_candidate_block_count"),
                    "sobel_v_candidate_block_count": _i(s, "sobel_v_candidate_block_count"),
                    "consensus_h_block_count": ch,
                    "consensus_v_block_count": cv,
                    "consensus_fail_block_count": _i(s, "consensus_fail_block_count"),
                    "cov_degenerate_block_count": _i(s, "cov_degenerate_block_count"),
                    "adaptive_kernel_success_block_count": success,
                    "total_block_count": total,
                    "adaptive_kernel_success_rate": success / total,
                    "consensus_pass_rate": (ch + cv) / total,
                    "dPSNR_Y_vs_J": _f(s, "psnr_y") - _f(j, "psnr_y"),
                    "dPSNR_RGB_vs_J": _f(s, "psnr_rgb") - _f(j, "psnr_rgb"),
                    "dBPP_vs_J": _f(s, "bpp") - _f(j, "bpp"),
                    "dPSNR_Y_vs_C": _f(s, "psnr_y") - _f(c, "psnr_y"),
                    "dPSNR_RGB_vs_C": _f(s, "psnr_rgb") - _f(c, "psnr_rgb"),
                    "dBPP_vs_C": _f(s, "bpp") - _f(c, "bpp"),
                }
            )

    return rows


def _build_summary(rows: list[dict]) -> list[dict]:
    by_tag: dict[str, list[dict]] = {}
    for r in rows:
        by_tag.setdefault(str(r["param_tag"]), []).append(r)

    out: list[dict] = []
    for tag, g in by_tag.items():
        first = g[0]
        out.append(
            {
                "param_tag": tag,
                "sobel_energy_min": first["sobel_energy_min"],
                "sobel_ratio_th": first["sobel_ratio_th"],
                "sobel_margin_th": first["sobel_margin_th"],
                "cov_eps": first["cov_eps"],
                "mean_bpp": mean(float(x["bpp"]) for x in g),
                "mean_psnr_y": mean(float(x["psnr_y"]) for x in g),
                "mean_psnr_rgb": mean(float(x["psnr_rgb"]) for x in g),
                "mean_enc_ms": mean(float(x["enc_ms"]) for x in g),
                "mean_dec_ms": mean(float(x["dec_ms"]) for x in g),
                "mean_adaptive_kernel_success_rate": mean(float(x["adaptive_kernel_success_rate"]) for x in g),
                "mean_consensus_pass_rate": mean(float(x["consensus_pass_rate"]) for x in g),
                "mean_dPSNR_Y_vs_J": mean(float(x["dPSNR_Y_vs_J"]) for x in g),
                "mean_dPSNR_RGB_vs_J": mean(float(x["dPSNR_RGB_vs_J"]) for x in g),
                "mean_dBPP_vs_J": mean(float(x["dBPP_vs_J"]) for x in g),
                "mean_dPSNR_Y_vs_C": mean(float(x["dPSNR_Y_vs_C"]) for x in g),
                "mean_dPSNR_RGB_vs_C": mean(float(x["dPSNR_RGB_vs_C"]) for x in g),
                "mean_dBPP_vs_C": mean(float(x["dBPP_vs_C"]) for x in g),
            }
        )

    out.sort(
        key=lambda x: (
            -float(x["mean_dPSNR_Y_vs_C"]),
            -float(x["mean_dPSNR_RGB_vs_C"]),
            float(x["mean_dBPP_vs_C"]),
        )
    )
    for i, r in enumerate(out, start=1):
        r["rank_by_C"] = i
    return out


def _dominates(a: dict, b: dict) -> bool:
    ay, argb, abpp = float(a["mean_dPSNR_Y_vs_C"]), float(a["mean_dPSNR_RGB_vs_C"]), float(a["mean_dBPP_vs_C"])
    by, brgb, bbpp = float(b["mean_dPSNR_Y_vs_C"]), float(b["mean_dPSNR_RGB_vs_C"]), float(b["mean_dBPP_vs_C"])
    not_worse = (ay >= by) and (argb >= brgb) and (abpp <= bbpp)
    strictly_better = (ay > by) or (argb > brgb) or (abpp < bbpp)
    return not_worse and strictly_better


def _build_pareto(summary: list[dict]) -> list[dict]:
    cand = [
        r
        for r in summary
        if float(r["mean_dPSNR_Y_vs_C"]) > 0.0 and float(r["mean_dPSNR_RGB_vs_C"]) > 0.0
    ]
    frontier: list[dict] = []
    for r in cand:
        dominated = False
        for o in cand:
            if o is r:
                continue
            if _dominates(o, r):
                dominated = True
                break
        if not dominated:
            frontier.append(r)

    frontier.sort(
        key=lambda x: (
            float(x["mean_dBPP_vs_C"]),
            -float(x["mean_dPSNR_Y_vs_C"]),
            -float(x["mean_dPSNR_RGB_vs_C"]),
        )
    )
    return frontier


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python tools/run_s_local_27.py <python_exe>")
    python_exe = sys.argv[1]

    rows = _build_rows(python_exe)
    _write_csv(ROWS_CSV, rows)

    summary = _build_summary(rows)
    _write_csv(SUMMARY_CSV, summary)

    pareto = _build_pareto(summary)
    _write_csv(PARETO_CSV, pareto)

    print(f"[DONE] rows={ROWS_CSV}")
    print(f"[DONE] summary={SUMMARY_CSV}")
    print(f"[DONE] pareto={PARETO_CSV}")


if __name__ == "__main__":
    main()
