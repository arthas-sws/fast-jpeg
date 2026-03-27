from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EvalConfig:
    config_key: str
    family: str
    gate_variant: str
    predictor_variant: str
    dir_ratio_thresh: float
    grad_consist_thresh: float
    edge_thresh: float
    none_fallback_thresh: float
    edge_reject_thresh: float
    edge_consistency_thresh: float
    linear_clip: float


@dataclass(frozen=True)
class EvalTask:
    cfg: EvalConfig
    quality: int
    image: Path


def parse_q_list(s: str) -> list[int]:
    out: list[int] = []
    for x in str(s).split(","):
        x = x.strip()
        if x:
            out.append(int(x))
    if not out:
        raise ValueError("Empty quality list")
    return out


def image_paths(dataset_dir: Path) -> list[Path]:
    exts = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
    return [p for p in sorted(dataset_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]


def load_reuse_rows(path: Path) -> dict[tuple[str, int, str], dict]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    keep_cols = [
        "quality",
        "image",
        "dBPP",
        "dPSNR_y",
        "dPSNR_y_edges",
        "d_bits_dc",
        "d_bits_ac_huff",
        "d_bits_ac_amp",
        "final_mode_mismatch_rate",
        "pred_sideinfo_bits",
        "final_mode_h_pct",
        "final_mode_v_pct",
        "final_mode_none_pct",
        "edge_mode_pref_match_pct",
        "base_bpp",
        "base_psnr_y",
        "base_psnr_y_edges",
        "pred_bpp",
        "pred_psnr_y",
        "pred_psnr_y_edges",
        "family",
        "gate_variant",
        "predictor_variant",
        "dir_ratio_thresh",
        "grad_consist_thresh",
        "edge_thresh",
        "none_fallback_thresh",
        "edge_reject_thresh",
        "edge_consistency_thresh",
        "linear_clip",
        "config_key",
    ]
    for c in keep_cols:
        if c not in df.columns:
            df[c] = np.nan

    out: dict[tuple[str, int, str], dict] = {}
    for _, row in df.iterrows():
        k = (str(row["config_key"]), int(row["quality"]), str(row["image"]))
        out[k] = {c: row[c] for c in keep_cols}
    return out


def run_eval_once(
    repo_root: Path,
    python_exe: str,
    out_root: Path,
    task: EvalTask,
    hvn_transform_experiment: str,
    hvn_t_h_path: str,
    hvn_t_v_path: str,
    hvn_sobel_energy_min: float,
    hvn_sobel_ratio_th: float,
    hvn_sobel_margin_th: float,
    hvn_cov_eps: float,
) -> dict:
    run_dir = out_root / task.cfg.config_key / f"q{task.quality:03d}" / task.image.stem
    run_dir.mkdir(parents=True, exist_ok=True)

    pvb_path = run_dir / "pred_vs_baseline_summary.json"
    pred_sum_path = run_dir / "pred_dct" / "summary.json"

    if not pvb_path.exists() or not pred_sum_path.exists():
        cmd = [
            python_exe,
            "bench_run_single.py",
            "--image",
            str(task.image),
            "--runs_dir",
            str(run_dir),
            "--quality",
            str(task.quality),
            "--adaptive_huffman",
            "1",
            "--predict_mode",
            "on",
            "--pred_variant",
            "hvn_det_nostream",
            "--pred_use_keep_fallback",
            "0",
            "--pred_tau",
            "1.0",
            "--pred_selector",
            "lshape",
            "--lshape_t",
            "3",
            "--pred_dc_gate",
            str(task.cfg.dir_ratio_thresh),
            "--pred_hv_gate",
            str(task.cfg.dir_ratio_thresh),
            "--residual_qscale",
            "1.0",
            "--hvn_gate_variant",
            str(task.cfg.gate_variant),
            "--hvn_grad_consist_thresh",
            str(task.cfg.grad_consist_thresh),
            "--hvn_edge_thresh",
            str(task.cfg.edge_thresh),
            "--hvn_none_fallback_thresh",
            str(task.cfg.none_fallback_thresh),
            "--hvn_edge_reject_thresh",
            str(task.cfg.edge_reject_thresh),
            "--hvn_edge_consistency_thresh",
            str(task.cfg.edge_consistency_thresh),
            "--hvn_predictor_variant",
            str(task.cfg.predictor_variant),
            "--hvn_linear_clip",
            str(task.cfg.linear_clip),
            "--hvn_transform_experiment",
            str(hvn_transform_experiment).upper(),
            "--hvn_sobel_energy_min",
            str(float(hvn_sobel_energy_min)),
            "--hvn_sobel_ratio_th",
            str(float(hvn_sobel_ratio_th)),
            "--hvn_sobel_margin_th",
            str(float(hvn_sobel_margin_th)),
            "--hvn_cov_eps",
            str(float(hvn_cov_eps)),
            "--save_first_n",
            "0",
        ]
        if str(hvn_transform_experiment).upper() in ("B", "C", "D", "E"):
            cmd.extend([
                "--hvn_t_h_path",
                str(hvn_t_h_path),
                "--hvn_t_v_path",
                str(hvn_t_v_path),
            ])
        subprocess.run(cmd, cwd=str(repo_root), check=True)

    with pvb_path.open("r", encoding="utf-8") as f:
        pvb = json.load(f)
    with pred_sum_path.open("r", encoding="utf-8") as f:
        ps = json.load(f)

    base = pvb.get("baseline", {})
    pred = pvb.get("predict", {})
    delta = pvb.get("delta_pred_minus_baseline", {})

    return {
        "quality": int(task.quality),
        "image": task.image.name,
        "runs_dir": str(run_dir),
        "dBPP": float(delta.get("dBPP", np.nan)),
        "dPSNR_y": float(delta.get("dPSNR_y", np.nan)),
        "dPSNR_y_edges": float(delta.get("dPSNR_y_edges", np.nan)),
        "d_bits_dc": float(delta.get("d_bits_dc", np.nan)),
        "d_bits_ac_huff": float(delta.get("d_bits_ac_huff", np.nan)),
        "d_bits_ac_amp": float(delta.get("d_bits_ac_amp", np.nan)),
        "final_mode_mismatch_rate": float(pred.get("final_mode_mismatch_rate", np.nan)),
        "pred_sideinfo_bits": float(pred.get("pred_sideinfo_bits", np.nan)),
        "final_mode_h_pct": float((ps.get("final_mode_h_pct") or {}).get("mean", np.nan)),
        "final_mode_v_pct": float((ps.get("final_mode_v_pct") or {}).get("mean", np.nan)),
        "final_mode_none_pct": float((ps.get("final_mode_none_pct") or {}).get("mean", np.nan)),
        "edge_mode_pref_match_pct": float((ps.get("edge_mode_pref_match_pct") or {}).get("mean", np.nan)),
        "base_bpp": float(base.get("bpp", np.nan)),
        "base_psnr_y": float(base.get("psnr_y", np.nan)),
        "base_psnr_y_edges": float(base.get("psnr_y_edges", np.nan)),
        "pred_bpp": float(pred.get("bpp", np.nan)),
        "pred_psnr_y": float(pred.get("psnr_y", np.nan)),
        "pred_psnr_y_edges": float(pred.get("psnr_y_edges", np.nan)),
        "family": task.cfg.family,
        "gate_variant": task.cfg.gate_variant,
        "predictor_variant": task.cfg.predictor_variant,
        "dir_ratio_thresh": float(task.cfg.dir_ratio_thresh),
        "grad_consist_thresh": float(task.cfg.grad_consist_thresh),
        "edge_thresh": float(task.cfg.edge_thresh),
        "none_fallback_thresh": float(task.cfg.none_fallback_thresh),
        "edge_reject_thresh": float(task.cfg.edge_reject_thresh),
        "edge_consistency_thresh": float(task.cfg.edge_consistency_thresh),
        "linear_clip": float(task.cfg.linear_clip),
        "config_key": task.cfg.config_key,
    }


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg, g in df.groupby("config_key"):
        rows.append(
            {
                "config_key": cfg,
                "family": g["family"].iloc[0],
                "mean_dBPP": float(g["dBPP"].mean()),
                "mean_dPSNR_y": float(g["dPSNR_y"].mean()),
                "mean_dPSNR_y_edges": float(g["dPSNR_y_edges"].mean()),
                "median_dBPP": float(g["dBPP"].median()),
                "median_dPSNR_y": float(g["dPSNR_y"].median()),
                "win_nonworse_rate": float(((g["dBPP"] <= 0) & (g["dPSNR_y"] >= 0)).mean()),
                "strict_win_rate": float(((g["dBPP"] < 0) & (g["dPSNR_y"] > 0)).mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_rd(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    q_agg = (
        df.groupby(["config_key", "quality"], as_index=False)
        .agg(
            pred_bpp=("pred_bpp", "mean"),
            pred_psnr_y=("pred_psnr_y", "mean"),
            pred_psnr_y_edges=("pred_psnr_y_edges", "mean"),
            base_bpp=("base_bpp", "mean"),
            base_psnr_y=("base_psnr_y", "mean"),
            base_psnr_y_edges=("base_psnr_y_edges", "mean"),
        )
    )
    baseline = q_agg.groupby("quality", as_index=False).agg(base_bpp=("base_bpp", "mean"), base_psnr_y=("base_psnr_y", "mean"), base_psnr_y_edges=("base_psnr_y_edges", "mean"))

    for y_col, y_base, y_name, out_name in [
        ("pred_psnr_y", "base_psnr_y", "PSNR_y", "rd_psnr_y.png"),
        ("pred_psnr_y_edges", "base_psnr_y_edges", "PSNR_y_edges", "rd_psnr_y_edges.png"),
    ]:
        plt.figure(figsize=(8, 6), dpi=150)
        bs = baseline.sort_values("base_bpp")
        plt.plot(bs["base_bpp"], bs[y_base], marker="o", linewidth=2.0, label="baseline")
        for cfg, g in q_agg.groupby("config_key"):
            gg = g.sort_values("pred_bpp")
            plt.plot(gg["pred_bpp"], gg[y_col], marker="o", linewidth=1.6, label=cfg)
        plt.xlabel("BPP")
        plt.ylabel(f"{y_name} (dB)")
        plt.title(f"Stable Threshold RD Curves ({y_name})")
        plt.grid(alpha=0.25)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(out_dir / out_name)
        plt.close()


def main() -> None:
    ap = argparse.ArgumentParser("Run stable-threshold RD curves on a small dataset")
    ap.add_argument("--stable_csv", required=True)
    ap.add_argument("--dataset_dir", default="test-img/screentest")
    ap.add_argument("--qualities", default="10,20,30,40,50,60,70,80,90,100")
    ap.add_argument("--reuse_rows_csv", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--hvn_transform_experiment", default="A", choices=["A", "B", "C", "D", "E", "S", "a", "b", "c", "d", "e", "s"])
    ap.add_argument("--hvn_t_h_path", default="")
    ap.add_argument("--hvn_t_v_path", default="")
    ap.add_argument("--hvn_sobel_energy_min", type=float, default=2.0)
    ap.add_argument("--hvn_sobel_ratio_th", type=float, default=1.2)
    ap.add_argument("--hvn_sobel_margin_th", type=float, default=0.08)
    ap.add_argument("--hvn_cov_eps", type=float, default=1e-3)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hvn_transform_experiment = str(args.hvn_transform_experiment).upper()
    hvn_t_h_path = str(args.hvn_t_h_path).strip()
    hvn_t_v_path = str(args.hvn_t_v_path).strip()
    hvn_sobel_energy_min = float(args.hvn_sobel_energy_min)
    hvn_sobel_ratio_th = float(args.hvn_sobel_ratio_th)
    hvn_sobel_margin_th = float(args.hvn_sobel_margin_th)
    hvn_cov_eps = float(args.hvn_cov_eps)
    if hvn_transform_experiment in ("B", "C", "D", "E") and (not hvn_t_h_path or not hvn_t_v_path):
        raise ValueError("--hvn_transform_experiment B/C/D/E requires both --hvn_t_h_path and --hvn_t_v_path")

    stable_df = pd.read_csv(args.stable_csv)
    # keep one unique config row if tracks point to same key
    stable_df = stable_df.drop_duplicates(subset=["config_key"], keep="first").reset_index(drop=True)

    configs: list[EvalConfig] = []
    for _, r in stable_df.iterrows():
        configs.append(
            EvalConfig(
                config_key=str(r["config_key"]),
                family=str(r["family"]),
                gate_variant=str(r["gate_variant"]),
                predictor_variant=str(r["predictor_variant"]),
                dir_ratio_thresh=float(r["dir_ratio_thresh"]),
                grad_consist_thresh=float(r["grad_consist_thresh"]),
                edge_thresh=float(r["edge_thresh"]),
                none_fallback_thresh=float(r["none_fallback_thresh"]),
                edge_reject_thresh=float(r["edge_reject_thresh"]),
                edge_consistency_thresh=float(r["edge_consistency_thresh"]),
                linear_clip=float(r["linear_clip"]),
            )
        )

    qualities = parse_q_list(args.qualities)
    imgs = image_paths(Path(args.dataset_dir))
    if not imgs:
        raise RuntimeError("No images found")

    reuse = load_reuse_rows(Path(args.reuse_rows_csv)) if args.reuse_rows_csv else {}

    rows: list[dict] = []
    tasks: list[EvalTask] = []
    for cfg in configs:
        for q in qualities:
            for img in imgs:
                key = (cfg.config_key, int(q), img.name)
                if key in reuse:
                    rows.append(dict(reuse[key]))
                else:
                    tasks.append(EvalTask(cfg=cfg, quality=int(q), image=img))

    print(f"[INFO] hvn_transform_experiment={hvn_transform_experiment}")
    print(f"[INFO] configs={len(configs)} images={len(imgs)} qualities={len(qualities)}")
    print(f"[INFO] reuse_rows={len(rows)} to_run={len(tasks)} workers={max(1, int(args.workers))}")

    if tasks:
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futures = [
                ex.submit(
                    run_eval_once,
                    repo_root,
                    sys.executable,
                    out_dir / "runs",
                    t,
                    hvn_transform_experiment,
                    hvn_t_h_path,
                    hvn_t_v_path,
                    hvn_sobel_energy_min,
                    hvn_sobel_ratio_th,
                    hvn_sobel_margin_th,
                    hvn_cov_eps,
                )
                for t in tasks
            ]
            done = 0
            for fu in as_completed(futures):
                rows.append(fu.result())
                done += 1
                if done % 20 == 0 or done == len(tasks):
                    print(f"[INFO] completed {done}/{len(tasks)}")

    df = pd.DataFrame(rows)
    df["quality"] = df["quality"].astype(int)
    df.to_csv(out_dir / "stable_rd_rows.csv", index=False, encoding="utf-8-sig")

    summary = dataset_summary(df)
    summary.to_csv(out_dir / "stable_rd_config_summary.csv", index=False, encoding="utf-8-sig")

    q_summary = (
        df.groupby(["quality", "config_key"], as_index=False)
        .agg(mean_dBPP=("dBPP", "mean"), mean_dPSNR_y=("dPSNR_y", "mean"), mean_dPSNR_y_edges=("dPSNR_y_edges", "mean"), pred_bpp=("pred_bpp", "mean"), pred_psnr_y=("pred_psnr_y", "mean"), base_bpp=("base_bpp", "mean"), base_psnr_y=("base_psnr_y", "mean"))
    )
    q_summary.to_csv(out_dir / "stable_rd_q_summary.csv", index=False, encoding="utf-8-sig")

    plot_rd(df, out_dir / "plots")
    print(f"[DONE] outputs: {out_dir}")


if __name__ == "__main__":
    main()
