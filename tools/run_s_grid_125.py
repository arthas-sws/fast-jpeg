from __future__ import annotations

import csv
import itertools
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


QUALITIES = [90, 95, 100]
ENERGY_GRID = [2.6, 2.8, 3.0, 3.2, 3.4]
RATIO_GRID = [1.35, 1.40, 1.45, 1.50, 1.55]
MARGIN_GRID = [0.10, 0.12, 0.14, 0.16, 0.18]
COV_EPS = 1e-3

PHASE_B_IMAGE = Path("test-img/screen.jpg")

PHASE_D_SCREEN_IMAGES = [
    Path("test-img/screen.jpg"),
    Path("test-img/screentest/001.png"),
    Path("test-img/screentest/002.png"),
]

PHASE_D_NATURAL_IMAGES = [
    Path("test-img/monkey.tiff"),
    Path("512test/00000001.png"),
    Path("512test/00000002.png"),
]

OUT_ROOT = Path("outputs/s_grid_125")
ROWS_CSV = OUT_ROOT / "s_grid_125_rows.csv"
SUMMARY_CSV = OUT_ROOT / "s_grid_125_summary.csv"
TOP20_CROSS_CSV = OUT_ROOT / "s_top20_cross_image_summary.csv"


@dataclass(frozen=True)
class Params:
    sobel_energy_min: float
    sobel_ratio_th: float
    sobel_margin_th: float

    @property
    def tag(self) -> str:
        return (
            f"e{self.sobel_energy_min:.1f}_"
            f"r{self.sobel_ratio_th:.2f}_"
            f"m{self.sobel_margin_th:.2f}"
        )


def _read_metrics_row(metrics_csv: Path) -> dict:
    with metrics_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        row = next(r)
    return row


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


def _run_bench(
    python_exe: str,
    runs_dir: Path,
    image: Path,
    quality: int,
    *,
    scheme: str,
    params: Params | None = None,
) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)

    if scheme == "JPEG_STD":
        metrics_csv = runs_dir / "baseline_dct" / "metrics.csv"
        if metrics_csv.exists():
            return metrics_csv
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
    elif scheme == "C":
        metrics_csv = runs_dir / "pred_dct" / "metrics.csv"
        if metrics_csv.exists():
            return metrics_csv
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
    elif scheme == "S":
        assert params is not None
        metrics_csv = runs_dir / "pred_dct" / "metrics.csv"
        if metrics_csv.exists():
            return metrics_csv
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
            str(params.sobel_energy_min),
            "--hvn_sobel_ratio_th",
            str(params.sobel_ratio_th),
            "--hvn_sobel_margin_th",
            str(params.sobel_margin_th),
            "--hvn_cov_eps",
            str(COV_EPS),
            "--save_first_n",
            "0",
        ]
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    subprocess.run(cmd, check=True)
    if not metrics_csv.exists():
        raise RuntimeError(f"Missing metrics after run: {metrics_csv}")
    return metrics_csv


def _build_phase_b_rows(python_exe: str) -> list[dict]:
    phase_a_root = OUT_ROOT / "phase_a_refs"
    phase_b_root = OUT_ROOT / "phase_b_grid"
    rows: list[dict] = []

    refs: dict[tuple[str, int], dict] = {}
    for q in QUALITIES:
        m_j = _read_metrics_row(
            _run_bench(
                python_exe,
                phase_a_root / "jpeg_std" / f"q{q}",
                PHASE_B_IMAGE,
                q,
                scheme="JPEG_STD",
            )
        )
        m_c = _read_metrics_row(
            _run_bench(
                python_exe,
                phase_a_root / "scheme_c" / f"q{q}",
                PHASE_B_IMAGE,
                q,
                scheme="C",
            )
        )
        refs[("JPEG_STD", q)] = m_j
        refs[("C", q)] = m_c

    for e, r, m in itertools.product(ENERGY_GRID, RATIO_GRID, MARGIN_GRID):
        p = Params(e, r, m)
        for q in QUALITIES:
            metrics_csv = _run_bench(
                python_exe,
                phase_b_root / p.tag / f"q{q}",
                PHASE_B_IMAGE,
                q,
                scheme="S",
                params=p,
            )
            s = _read_metrics_row(metrics_csv)
            j = refs[("JPEG_STD", q)]
            c = refs[("C", q)]

            h = _i(s, "h_block_count")
            v = _i(s, "v_block_count")
            n = _i(s, "none_block_count")
            total = int(h + v + n)
            if total <= 0:
                total = 4096

            kernel_success = _i(s, "adaptive_kernel_success_block_count")
            consensus_h = _i(s, "consensus_h_block_count")
            consensus_v = _i(s, "consensus_v_block_count")

            row = {
                "image": str(PHASE_B_IMAGE),
                "quality": q,
                "param_tag": p.tag,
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
                "consensus_h_block_count": consensus_h,
                "consensus_v_block_count": consensus_v,
                "consensus_fail_block_count": _i(s, "consensus_fail_block_count"),
                "cov_degenerate_block_count": _i(s, "cov_degenerate_block_count"),
                "adaptive_kernel_success_block_count": kernel_success,
                "total_block_count": total,
                "adaptive_kernel_success_rate": float(kernel_success / total),
                "consensus_pass_rate": float((consensus_h + consensus_v) / total),
                "jpeg_std_bpp": _f(j, "bpp"),
                "jpeg_std_psnr_y": _f(j, "psnr_y"),
                "jpeg_std_psnr_rgb": _f(j, "psnr_rgb"),
                "jpeg_std_enc_ms": _f(j, "enc_ms"),
                "jpeg_std_dec_ms": _f(j, "dec_ms"),
                "c_bpp": _f(c, "bpp"),
                "c_psnr_y": _f(c, "psnr_y"),
                "c_psnr_rgb": _f(c, "psnr_rgb"),
                "c_enc_ms": _f(c, "enc_ms"),
                "c_dec_ms": _f(c, "dec_ms"),
                "dpsnr_y_vs_j": _f(s, "psnr_y") - _f(j, "psnr_y"),
                "dpsnr_rgb_vs_j": _f(s, "psnr_rgb") - _f(j, "psnr_rgb"),
                "dbpp_vs_j": _f(s, "bpp") - _f(j, "bpp"),
                "dpsnr_y_vs_c": _f(s, "psnr_y") - _f(c, "psnr_y"),
                "dpsnr_rgb_vs_c": _f(s, "psnr_rgb") - _f(c, "psnr_rgb"),
                "dbpp_vs_c": _f(s, "bpp") - _f(c, "bpp"),
            }
            rows.append(row)

    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _score_row(s: dict) -> float:
    # Prefer RD gains first, then complexity penalty vs C.
    gain = (
        2.0 * float(s["mean_dPSNR_Y_vs_C"])
        + 1.0 * float(s["mean_dPSNR_RGB_vs_C"])
        + 1.0 * float(s["mean_dPSNR_Y_vs_J"])
        + 0.5 * float(s["mean_dPSNR_RGB_vs_J"])
    )
    cost = (
        4.0 * float(s["mean_dBPP_vs_C"])
        + 2.0 * float(s["mean_dBPP_vs_J"])
        + 0.00015 * max(float(s["mean_enc_ms"]) - float(s["mean_c_enc_ms"]), 0.0)
        + 0.00010 * max(float(s["mean_dec_ms"]) - float(s["mean_c_dec_ms"]), 0.0)
    )
    return float(gain - cost)


def _build_summary(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for r in rows:
        grouped.setdefault(str(r["param_tag"]), []).append(r)

    out: list[dict] = []
    for tag, g in grouped.items():
        first = g[0]
        s = {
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
            "mean_dPSNR_Y_vs_J": mean(float(x["dpsnr_y_vs_j"]) for x in g),
            "mean_dPSNR_RGB_vs_J": mean(float(x["dpsnr_rgb_vs_j"]) for x in g),
            "mean_dBPP_vs_J": mean(float(x["dbpp_vs_j"]) for x in g),
            "mean_dPSNR_Y_vs_C": mean(float(x["dpsnr_y_vs_c"]) for x in g),
            "mean_dPSNR_RGB_vs_C": mean(float(x["dpsnr_rgb_vs_c"]) for x in g),
            "mean_dBPP_vs_C": mean(float(x["dbpp_vs_c"]) for x in g),
            "mean_jpeg_std_enc_ms": mean(float(x["jpeg_std_enc_ms"]) for x in g),
            "mean_jpeg_std_dec_ms": mean(float(x["jpeg_std_dec_ms"]) for x in g),
            "mean_c_enc_ms": mean(float(x["c_enc_ms"]) for x in g),
            "mean_c_dec_ms": mean(float(x["c_dec_ms"]) for x in g),
        }
        s["score"] = _score_row(s)
        out.append(s)

    out.sort(key=lambda x: float(x["score"]), reverse=True)
    for i, r in enumerate(out, start=1):
        r["rank"] = i
    return out


def _build_cross_image_summary(python_exe: str, top20: list[dict]) -> list[dict]:
    phase_d_root = OUT_ROOT / "phase_d_top20_cross"
    images = PHASE_D_SCREEN_IMAGES + PHASE_D_NATURAL_IMAGES

    per_param_rows: dict[str, list[dict]] = {str(t["param_tag"]): [] for t in top20}

    for img in images:
        for q in QUALITIES:
            j_metrics = _read_metrics_row(
                _run_bench(
                    python_exe,
                    phase_d_root / "refs" / img.stem / "jpeg_std" / f"q{q}",
                    img,
                    q,
                    scheme="JPEG_STD",
                )
            )
            c_metrics = _read_metrics_row(
                _run_bench(
                    python_exe,
                    phase_d_root / "refs" / img.stem / "scheme_c" / f"q{q}",
                    img,
                    q,
                    scheme="C",
                )
            )

            for t in top20:
                p = Params(
                    float(t["sobel_energy_min"]),
                    float(t["sobel_ratio_th"]),
                    float(t["sobel_margin_th"]),
                )
                s_metrics = _read_metrics_row(
                    _run_bench(
                        python_exe,
                        phase_d_root / t["param_tag"] / img.stem / f"q{q}",
                        img,
                        q,
                        scheme="S",
                        params=p,
                    )
                )

                h = _i(s_metrics, "h_block_count")
                v = _i(s_metrics, "v_block_count")
                n = _i(s_metrics, "none_block_count")
                total = int(h + v + n)
                if total <= 0:
                    total = 4096

                row = {
                    "image": str(img),
                    "image_group": "screen" if img in PHASE_D_SCREEN_IMAGES else "natural",
                    "quality": q,
                    "param_tag": t["param_tag"],
                    "sobel_energy_min": p.sobel_energy_min,
                    "sobel_ratio_th": p.sobel_ratio_th,
                    "sobel_margin_th": p.sobel_margin_th,
                    "bpp": _f(s_metrics, "bpp"),
                    "psnr_y": _f(s_metrics, "psnr_y"),
                    "psnr_rgb": _f(s_metrics, "psnr_rgb"),
                    "enc_ms": _f(s_metrics, "enc_ms"),
                    "dec_ms": _f(s_metrics, "dec_ms"),
                    "adaptive_kernel_success_rate": _i(s_metrics, "adaptive_kernel_success_block_count") / total,
                    "consensus_pass_rate": (
                        _i(s_metrics, "consensus_h_block_count") + _i(s_metrics, "consensus_v_block_count")
                    ) / total,
                    "dpsnr_y_vs_j": _f(s_metrics, "psnr_y") - _f(j_metrics, "psnr_y"),
                    "dpsnr_rgb_vs_j": _f(s_metrics, "psnr_rgb") - _f(j_metrics, "psnr_rgb"),
                    "dbpp_vs_j": _f(s_metrics, "bpp") - _f(j_metrics, "bpp"),
                    "dpsnr_y_vs_c": _f(s_metrics, "psnr_y") - _f(c_metrics, "psnr_y"),
                    "dpsnr_rgb_vs_c": _f(s_metrics, "psnr_rgb") - _f(c_metrics, "psnr_rgb"),
                    "dbpp_vs_c": _f(s_metrics, "bpp") - _f(c_metrics, "bpp"),
                }
                per_param_rows[str(t["param_tag"])].append(row)

    out: list[dict] = []
    for t in top20:
        tag = str(t["param_tag"])
        g = per_param_rows[tag]
        g_screen = [x for x in g if x["image_group"] == "screen"]
        g_natural = [x for x in g if x["image_group"] == "natural"]
        out.append(
            {
                "param_tag": tag,
                "sobel_energy_min": t["sobel_energy_min"],
                "sobel_ratio_th": t["sobel_ratio_th"],
                "sobel_margin_th": t["sobel_margin_th"],
                "phase_b_rank": t["rank"],
                "overall_mean_dPSNR_Y_vs_J": mean(float(x["dpsnr_y_vs_j"]) for x in g),
                "overall_mean_dPSNR_RGB_vs_J": mean(float(x["dpsnr_rgb_vs_j"]) for x in g),
                "overall_mean_dBPP_vs_J": mean(float(x["dbpp_vs_j"]) for x in g),
                "overall_mean_dPSNR_Y_vs_C": mean(float(x["dpsnr_y_vs_c"]) for x in g),
                "overall_mean_dPSNR_RGB_vs_C": mean(float(x["dpsnr_rgb_vs_c"]) for x in g),
                "overall_mean_dBPP_vs_C": mean(float(x["dbpp_vs_c"]) for x in g),
                "screen_mean_dPSNR_Y_vs_C": mean(float(x["dpsnr_y_vs_c"]) for x in g_screen),
                "screen_mean_dBPP_vs_C": mean(float(x["dbpp_vs_c"]) for x in g_screen),
                "natural_mean_dPSNR_Y_vs_C": mean(float(x["dpsnr_y_vs_c"]) for x in g_natural),
                "natural_mean_dBPP_vs_C": mean(float(x["dbpp_vs_c"]) for x in g_natural),
                "overall_mean_enc_ms": mean(float(x["enc_ms"]) for x in g),
                "overall_mean_dec_ms": mean(float(x["dec_ms"]) for x in g),
            }
        )

    out.sort(key=lambda x: int(x["phase_b_rank"]))
    return out


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python tools/run_s_grid_125.py <python_exe>")
    python_exe = sys.argv[1]

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    rows = _build_phase_b_rows(python_exe)
    _write_csv(ROWS_CSV, rows)

    summary = _build_summary(rows)
    _write_csv(SUMMARY_CSV, summary)

    top20 = summary[:20]
    top20_cross = _build_cross_image_summary(python_exe, top20)
    _write_csv(TOP20_CROSS_CSV, top20_cross)

    meta = {
        "phase_b_image": str(PHASE_B_IMAGE),
        "qualities": QUALITIES,
        "energy_grid": ENERGY_GRID,
        "ratio_grid": RATIO_GRID,
        "margin_grid": MARGIN_GRID,
        "cov_eps": COV_EPS,
        "phase_d_screen_images": [str(x) for x in PHASE_D_SCREEN_IMAGES],
        "phase_d_natural_images": [str(x) for x in PHASE_D_NATURAL_IMAGES],
        "rows_csv": str(ROWS_CSV),
        "summary_csv": str(SUMMARY_CSV),
        "top20_cross_csv": str(TOP20_CROSS_CSV),
    }
    (OUT_ROOT / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] rows={ROWS_CSV}")
    print(f"[DONE] summary={SUMMARY_CSV}")
    print(f"[DONE] top20_cross={TOP20_CROSS_CSV}")


if __name__ == "__main__":
    main()
