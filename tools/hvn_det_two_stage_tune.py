from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _parse_q_list(s: str) -> list[int]:
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    if not out:
        raise ValueError(f"Empty Q list: {s}")
    return out


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _image_paths(dataset_dir: Path) -> list[Path]:
    exts = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
    files = [p for p in sorted(dataset_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]
    return files


def _pick_representative_subset(images: list[Path], subset_size: int) -> list[Path]:
    if subset_size <= 0 or subset_size >= len(images):
        return list(images)
    idx = np.linspace(0, len(images) - 1, subset_size, dtype=int)
    idx = np.unique(idx)
    return [images[int(i)] for i in idx]


def _write_subset_manifest(*, all_images: list[Path], subset_images: list[Path], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pos = {str(p): i for i, p in enumerate(all_images)}
    rows = []
    for rank, p in enumerate(subset_images, start=1):
        k = str(p)
        rows.append(
            {
                "subset_rank": int(rank),
                "global_index": int(pos.get(k, -1)),
                "image_name": p.name,
                "image_path": str(p),
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


@dataclass
class EvalConfig:
    family: str
    gate_variant: str
    predictor_variant: str
    pred_hv_gate: float
    hvn_grad_consist_thresh: float
    hvn_edge_thresh: float
    hvn_none_fallback_thresh: float
    hvn_edge_reject_thresh: float
    hvn_edge_consistency_thresh: float
    hvn_linear_clip: float

    def key(self) -> str:
        return (
            f"{self.family}__gate_{self.gate_variant}__pred_{self.predictor_variant}"
            f"__dir_{self.pred_hv_gate:.3f}__gct_{self.hvn_grad_consist_thresh:.3f}"
            f"__eth_{self.hvn_edge_thresh:.3f}__nft_{self.hvn_none_fallback_thresh:.3f}"
            f"__ert_{self.hvn_edge_reject_thresh:.3f}__ecs_{self.hvn_edge_consistency_thresh:.3f}"
            f"__clip_{self.hvn_linear_clip:.3f}"
        )

    def to_dict(self) -> dict:
        return {
            "family": self.family,
            "gate_variant": self.gate_variant,
            "predictor_variant": self.predictor_variant,
            "dir_ratio_thresh": self.pred_hv_gate,
            "grad_consist_thresh": self.hvn_grad_consist_thresh,
            "edge_thresh": self.hvn_edge_thresh,
            "none_fallback_thresh": self.hvn_none_fallback_thresh,
            "edge_reject_thresh": self.hvn_edge_reject_thresh,
            "edge_consistency_thresh": self.hvn_edge_consistency_thresh,
            "linear_clip": self.hvn_linear_clip,
            "config_key": self.key(),
        }


def _run_eval_once(
    *,
    python_exe: str,
    repo_root: Path,
    image: Path,
    quality: int,
    out_dir: Path,
    cfg: EvalConfig,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pvb_path = out_dir / "pred_vs_baseline_summary.json"
    pred_sum_path = out_dir / "pred_dct" / "summary.json"

    if not pvb_path.exists() or not pred_sum_path.exists():
        cmd = [
            python_exe,
            "bench_run_single.py",
            "--image",
            str(image),
            "--runs_dir",
            str(out_dir),
            "--quality",
            str(int(quality)),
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
            str(float(cfg.pred_hv_gate)),
            "--pred_hv_gate",
            str(float(cfg.pred_hv_gate)),
            "--residual_qscale",
            "1.0",
            "--hvn_gate_variant",
            str(cfg.gate_variant),
            "--hvn_grad_consist_thresh",
            str(float(cfg.hvn_grad_consist_thresh)),
            "--hvn_edge_thresh",
            str(float(cfg.hvn_edge_thresh)),
            "--hvn_none_fallback_thresh",
            str(float(cfg.hvn_none_fallback_thresh)),
            "--hvn_edge_reject_thresh",
            str(float(cfg.hvn_edge_reject_thresh)),
            "--hvn_edge_consistency_thresh",
            str(float(cfg.hvn_edge_consistency_thresh)),
            "--hvn_predictor_variant",
            str(cfg.predictor_variant),
            "--hvn_linear_clip",
            str(float(cfg.hvn_linear_clip)),
            "--save_first_n",
            "0",
        ]
        subprocess.run(cmd, cwd=str(repo_root), check=True)

    pvb = _load_json(pvb_path)
    ps = _load_json(pred_sum_path)

    base = pvb.get("baseline", {})
    pred = pvb.get("predict", {})
    delta = pvb.get("delta_pred_minus_baseline", {})

    row = {
        "quality": int(quality),
        "image": image.name,
        "runs_dir": str(out_dir),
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
    }
    row.update(cfg.to_dict())
    return row


def _phase1_candidates() -> list[EvalConfig]:
    out: list[EvalConfig] = []

    for d, nft in itertools.product([1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0], [0.0, 0.05, 0.1, 0.15, 0.2]):
        out.append(
            EvalConfig(
                family="gate_ratio__pred_copy",
                gate_variant="ratio",
                predictor_variant="copy",
                pred_hv_gate=float(d),
                hvn_grad_consist_thresh=0.15,
                hvn_edge_thresh=2.0,
                hvn_none_fallback_thresh=float(nft),
                hvn_edge_reject_thresh=0.0,
                hvn_edge_consistency_thresh=0.15,
                hvn_linear_clip=10.0,
            )
        )

    for gct, d, ert in itertools.product([0.05, 0.1, 0.15, 0.2, 0.25, 0.3], [1.1, 1.2, 1.3, 1.4, 1.5], [0.0, 0.05, 0.1, 0.15]):
        out.append(
            EvalConfig(
                family="gate_grad_consistency__pred_copy",
                gate_variant="grad_consistency",
                predictor_variant="copy",
                pred_hv_gate=float(d),
                hvn_grad_consist_thresh=float(gct),
                hvn_edge_thresh=2.0,
                hvn_none_fallback_thresh=0.0,
                hvn_edge_reject_thresh=float(ert),
                hvn_edge_consistency_thresh=0.15,
                hvn_linear_clip=10.0,
            )
        )

    for et, d, ecs in itertools.product([2, 4, 6, 8, 10, 12], [1.1, 1.2, 1.3, 1.4, 1.5], [0.05, 0.1, 0.15, 0.2]):
        out.append(
            EvalConfig(
                family="gate_edge_sensitive__pred_copy",
                gate_variant="edge_sensitive",
                predictor_variant="copy",
                pred_hv_gate=float(d),
                hvn_grad_consist_thresh=0.15,
                hvn_edge_thresh=float(et),
                hvn_none_fallback_thresh=0.0,
                hvn_edge_reject_thresh=0.0,
                hvn_edge_consistency_thresh=float(ecs),
                hvn_linear_clip=10.0,
            )
        )

    for gct, clip, d in itertools.product([0.05, 0.1, 0.15, 0.2, 0.25], [1, 2, 3, 4, 6, 8], [1.1, 1.2, 1.3, 1.4]):
        out.append(
            EvalConfig(
                family="gate_grad_consistency__pred_linear",
                gate_variant="grad_consistency",
                predictor_variant="linear",
                pred_hv_gate=float(d),
                hvn_grad_consist_thresh=float(gct),
                hvn_edge_thresh=2.0,
                hvn_none_fallback_thresh=0.0,
                hvn_edge_reject_thresh=0.0,
                hvn_edge_consistency_thresh=0.15,
                hvn_linear_clip=float(clip),
            )
        )

    return out


def _hard_filter(df: pd.DataFrame) -> pd.DataFrame:
    keep = df.copy()
    keep = keep[keep["final_mode_mismatch_rate"] == 0.0]
    keep = keep[keep["pred_sideinfo_bits"] == 0.0]
    keep = keep[keep["dPSNR_y_edges"] >= -0.2]
    keep = keep[~((keep["dBPP"] > 0.01) & (keep["dPSNR_y"] <= 0.0))]
    return keep


def _pick_top3_per_family(df: pd.DataFrame) -> pd.DataFrame:
    picks: list[pd.Series] = []
    for family, g in df.groupby("family"):
        gg = g.copy()
        gg["score_bal"] = gg["dPSNR_y"] + 0.25 * gg["dPSNR_y_edges"] - 1.5 * np.maximum(gg["dBPP"], 0.0)

        bal = gg.sort_values(["score_bal", "dPSNR_y", "dBPP"], ascending=[False, False, True]).head(1)
        qual = gg.sort_values(["dPSNR_y", "dPSNR_y_edges", "dBPP"], ascending=[False, False, True]).head(1)
        rate = gg.sort_values(["dBPP", "dPSNR_y", "dPSNR_y_edges"], ascending=[True, False, False]).head(1)

        used = set()
        for tag, part in [("balanced", bal), ("quality", qual), ("bitrate", rate)]:
            if part.empty:
                continue
            row = part.iloc[0].copy()
            if row["config_key"] in used:
                alt = gg[~gg["config_key"].isin(used)]
                if alt.empty:
                    continue
                if tag == "balanced":
                    row = alt.sort_values(["score_bal", "dPSNR_y", "dBPP"], ascending=[False, False, True]).iloc[0].copy()
                elif tag == "quality":
                    row = alt.sort_values(["dPSNR_y", "dPSNR_y_edges", "dBPP"], ascending=[False, False, True]).iloc[0].copy()
                else:
                    row = alt.sort_values(["dBPP", "dPSNR_y", "dPSNR_y_edges"], ascending=[True, False, False]).iloc[0].copy()
            row["pick_type"] = tag
            used.add(str(row["config_key"]))
            picks.append(row)
    if not picks:
        return pd.DataFrame()
    return pd.DataFrame(picks)


def _aggregate_config(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    group_cols = [
        "config_key",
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
    ]
    metric_cols = [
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
    ]
    out = df.groupby(group_cols, dropna=False)[metric_cols].mean().reset_index()
    return out


def _write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg, g in df.groupby("config_key"):
        per_img = g.groupby("image", as_index=False)["dPSNR_y_edges"].mean()
        k = max(1, int(np.ceil(0.2 * len(per_img))))
        worst20 = per_img.sort_values("dPSNR_y_edges").head(k)["dPSNR_y_edges"].mean()

        rows.append(
            {
                "config_key": cfg,
                "family": g["family"].iloc[0],
                "mean_dBPP": float(g["dBPP"].mean()),
                "mean_dPSNR_y": float(g["dPSNR_y"].mean()),
                "mean_dPSNR_y_edges": float(g["dPSNR_y_edges"].mean()),
                "median_dBPP": float(g["dBPP"].median()),
                "median_dPSNR_y": float(g["dPSNR_y"].median()),
                "worst20_mean_dPSNR_y_edges": float(worst20),
                "win_psnr_y_count": int((g["dPSNR_y"] > 0).sum()),
                "lose_psnr_y_count": int((g["dPSNR_y"] <= 0).sum()),
                "win_bpp_count": int((g["dBPP"] < 0).sum()),
                "lose_bpp_count": int((g["dBPP"] >= 0).sum()),
                "win_joint_count": int(((g["dPSNR_y"] > 0) & (g["dBPP"] <= 0)).sum()),
                "lose_joint_count": int(((g["dPSNR_y"] <= 0) & (g["dBPP"] > 0)).sum()),
            }
        )
    return pd.DataFrame(rows)


def _plot_dataset_rd(df: pd.DataFrame, out_dir: Path, prefix: str) -> None:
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

    for y_col, y_name, out_name in [
        ("pred_psnr_y", "PSNR_y", f"{prefix}_rd_dataset_psnr_y.png"),
        ("pred_psnr_y_edges", "PSNR_y_edges", f"{prefix}_rd_dataset_psnr_y_edges.png"),
    ]:
        plt.figure(figsize=(8, 6), dpi=150)
        bs = baseline.sort_values("base_bpp")
        plt.plot(bs["base_bpp"], bs["base_psnr_y" if y_col == "pred_psnr_y" else "base_psnr_y_edges"], marker="o", linewidth=2.0, label="baseline")

        for cfg, g in q_agg.groupby("config_key"):
            gg = g.sort_values("pred_bpp")
            plt.plot(gg["pred_bpp"], gg[y_col], marker="o", linewidth=1.6, label=cfg)

        plt.xlabel("BPP")
        plt.ylabel(f"{y_name} (dB)")
        plt.title(f"Dataset RD Curves ({y_name})")
        plt.grid(alpha=0.25)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(out_dir / out_name)
        plt.close()


def main() -> None:
    ap = argparse.ArgumentParser("Two-stage tuner for hvn_det_nostream representative combos")
    ap.add_argument("--phase1_image", default="test-img/screen.jpg")
    ap.add_argument("--dataset_dir", default="test-img/screentest")
    ap.add_argument("--out_dir", default="outputs/rd_hvn_det_nostream_two_stage")
    ap.add_argument("--phase1_qs", default="40,50")
    ap.add_argument("--phase2_core_qs", default="40,50,60,70,80")
    ap.add_argument("--phase2_full_qs", default="10,20,30,40,50,60,70,80,90,100")
    ap.add_argument("--phase2_subset_size", type=int, default=24, help="Representative subset size for intermediate validation.")
    ap.add_argument("--phase2_topk_fullset", type=int, default=4, help="Top configs from subset stage to move to full dataset core validation.")
    ap.add_argument("--phase2_topk_fullq", type=int, default=4)
    ap.add_argument("--max_dataset_images", type=int, default=0, help="0 means all images in dataset_dir")
    ap.add_argument("--phase1_max_candidates", type=int, default=0, help="0 means use all phase1 candidates")
    ap.add_argument("--skip_phase1", action="store_true", help="Reuse existing phase1 selection CSV instead of rerunning phase1.")
    ap.add_argument("--phase2_subset_only", action="store_true", help="Run only phase2 subset stage and stop before fullset/fullq.")
    ap.add_argument("--phase2_subset_shard_index", type=int, default=0, help="0-based shard index for subset parallelism.")
    ap.add_argument("--phase2_subset_shard_count", type=int, default=1, help="Total shard count for subset parallelism.")
    ap.add_argument("--skip_phase2", action="store_true")
    ap.add_argument("--skip_phase2_fullq", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    phase1_qs = _parse_q_list(args.phase1_qs)
    if len(phase1_qs) < 2:
        raise ValueError("phase1_qs must include at least two points (recommended: 40,50).")
    phase2_core_qs = _parse_q_list(args.phase2_core_qs)
    phase2_full_qs = _parse_q_list(args.phase2_full_qs)

    phase1_img = Path(args.phase1_image)
    if not phase1_img.exists():
        raise FileNotFoundError(f"phase1 image not found: {phase1_img}")

    all_candidates = _phase1_candidates()
    if int(args.phase1_max_candidates) > 0:
        candidates = all_candidates[: int(args.phase1_max_candidates)]
    else:
        candidates = all_candidates

    phase1_keep = pd.DataFrame()

    if args.skip_phase1:
        picks_path = out_root / "phase1" / "phase1_selected_top3_per_family.csv"
        if not picks_path.exists():
            raise FileNotFoundError(f"--skip_phase1 requested but missing: {picks_path}")
        picks = pd.read_csv(picks_path)
        if picks.empty:
            raise RuntimeError("phase1_selected_top3_per_family.csv is empty")
        selected_keys = set(picks["config_key"].astype(str).tolist())
        selected_cfgs = [c for c in all_candidates if c.key() in selected_keys]
        if not selected_cfgs:
            raise RuntimeError("No selected configs matched known phase1 candidates")
        print(f"[PHASE1] skipped, reused selection: {len(selected_cfgs)} configs")
    else:
        print(f"[PHASE1] candidates: {len(candidates)}")

        phase1_rows = []
        for i, cfg in enumerate(candidates, start=1):
            print(f"[PHASE1] {i}/{len(candidates)} {cfg.key()}")
            for q in phase1_qs:
                run_dir = out_root / "phase1" / cfg.key() / f"q{q:03d}"
                row = _run_eval_once(
                    python_exe=sys.executable,
                    repo_root=repo_root,
                    image=phase1_img,
                    quality=q,
                    out_dir=run_dir,
                    cfg=cfg,
                )
                phase1_rows.append(row)

        phase1_raw = pd.DataFrame(phase1_rows)
        phase1_raw.to_csv(out_root / "phase1" / "phase1_raw_rows.csv", index=False, encoding="utf-8-sig")

        phase1_agg = _aggregate_config(phase1_rows)
        phase1_agg.to_csv(out_root / "phase1" / "phase1_agg.csv", index=False, encoding="utf-8-sig")

        phase1_keep = _hard_filter(phase1_agg)
        phase1_keep.to_csv(out_root / "phase1" / "phase1_after_hard_filter.csv", index=False, encoding="utf-8-sig")

        picks = _pick_top3_per_family(phase1_keep)
        picks.to_csv(out_root / "phase1" / "phase1_selected_top3_per_family.csv", index=False, encoding="utf-8-sig")

        if picks.empty:
            raise RuntimeError("No config survived phase1 selection")

        selected_keys = set(picks["config_key"].astype(str).tolist())
        selected_cfgs = [c for c in candidates if c.key() in selected_keys]

    if args.skip_phase2:
        meta = {
            "phase1_image": str(phase1_img),
            "phase1_qs": phase1_qs,
            "phase1_candidates": int(len(candidates)),
            "phase1_selected": int(len(selected_cfgs)),
            "phase2_skipped": True,
        }
        with (out_root / "run_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print("[DONE] phase1 only outputs:", out_root)
        return

    dataset_dir = Path(args.dataset_dir)
    imgs = _image_paths(dataset_dir)
    if int(args.max_dataset_images) > 0:
        imgs = imgs[: int(args.max_dataset_images)]
    if not imgs:
        raise RuntimeError(f"No images found in dataset_dir: {dataset_dir}")

    subset_size = max(0, int(args.phase2_subset_size))
    imgs_subset = _pick_representative_subset(imgs, subset_size)
    if not imgs_subset:
        raise RuntimeError("Empty subset after representative sampling")
    _write_subset_manifest(
        all_images=imgs,
        subset_images=imgs_subset,
        out_csv=out_root / "phase2_subset" / "subset_manifest.csv",
    )

    shard_count = max(1, int(args.phase2_subset_shard_count))
    shard_index = int(args.phase2_subset_shard_index)
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(f"Invalid shard index/count: index={shard_index}, count={shard_count}")

    selected_cfgs_subset = [c for idx, c in enumerate(selected_cfgs) if (idx % shard_count) == shard_index]
    if not selected_cfgs_subset:
        print(f"[PHASE2-SUBSET] shard {shard_index}/{shard_count} has no assigned configs; exiting.")
        return

    print(
        f"[PHASE2-SUBSET] selected configs(all): {len(selected_cfgs)}, assigned(shard): {len(selected_cfgs_subset)}, "
        f"subset_images: {len(imgs_subset)}/{len(imgs)}, q(core): {phase2_core_qs}"
    )

    # Phase2 subset: quick generalization check on representative subset.
    phase2_subset_rows = []
    for ci, cfg in enumerate(selected_cfgs_subset, start=1):
        print(f"[PHASE2-SUBSET] cfg {ci}/{len(selected_cfgs_subset)} {cfg.key()}")
        for qi, q in enumerate(phase2_core_qs, start=1):
            print(f"[PHASE2-SUBSET]   q {qi}/{len(phase2_core_qs)} -> Q={q}")
            for img in imgs_subset:
                run_dir = out_root / "phase2_subset" / cfg.key() / f"q{q:03d}" / img.stem
                row = _run_eval_once(
                    python_exe=sys.executable,
                    repo_root=repo_root,
                    image=img,
                    quality=q,
                    out_dir=run_dir,
                    cfg=cfg,
                )
                phase2_subset_rows.append(row)

    phase2_subset_df = pd.DataFrame(phase2_subset_rows)
    if shard_count > 1:
        shard_tag = f"shard{shard_index:02d}of{shard_count:02d}"
        phase2_subset_df.to_csv(out_root / "phase2_subset" / f"phase2_subset_rows_{shard_tag}.csv", index=False, encoding="utf-8-sig")
        print(f"[PHASE2-SUBSET] shard rows written: {shard_tag}")
        print("[PHASE2-SUBSET] shard mode active: summary/ranking generation is skipped; merge shards after all complete.")
        return
    phase2_subset_df.to_csv(out_root / "phase2_subset" / "phase2_subset_rows.csv", index=False, encoding="utf-8-sig")

    phase2_subset_summary = _dataset_summary(phase2_subset_df)
    phase2_subset_summary.to_csv(out_root / "phase2_subset" / "phase2_subset_summary.csv", index=False, encoding="utf-8-sig")

    phase2_subset_rank = phase2_subset_summary.copy()
    phase2_subset_rank["rank_score"] = (
        phase2_subset_rank["mean_dPSNR_y"]
        + 0.3 * phase2_subset_rank["mean_dPSNR_y_edges"]
        - 1.0 * np.maximum(phase2_subset_rank["mean_dBPP"], 0.0)
    )
    phase2_subset_rank = phase2_subset_rank.sort_values("rank_score", ascending=False)
    phase2_subset_rank.to_csv(out_root / "phase2_subset" / "phase2_subset_ranked.csv", index=False, encoding="utf-8-sig")

    _plot_dataset_rd(phase2_subset_df, out_root / "phase2_subset" / "plots", "subset")

    if args.phase2_subset_only:
        meta = {
            "phase1_image": str(phase1_img),
            "dataset_dir": str(dataset_dir),
            "n_dataset_images": int(len(imgs)),
            "n_subset_images": int(len(imgs_subset)),
            "phase1_qs": phase1_qs,
            "phase2_core_qs": phase2_core_qs,
            "phase1_selected": int(len(selected_cfgs)),
            "phase2_subset_only": True,
        }
        with (out_root / "run_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print("[DONE] subset-only outputs:", out_root)
        return

    topk_fullset = max(1, int(args.phase2_topk_fullset))
    top_cfg_keys_core = phase2_subset_rank["config_key"].head(topk_fullset).astype(str).tolist()
    core_cfgs = [c for c in selected_cfgs if c.key() in set(top_cfg_keys_core)]

    print(f"[PHASE2-FULLSET] promoted configs: {len(core_cfgs)}, images: {len(imgs)}, q(core): {phase2_core_qs}")
    phase2_rows = []
    for ci, cfg in enumerate(core_cfgs, start=1):
        print(f"[PHASE2-FULLSET] cfg {ci}/{len(core_cfgs)} {cfg.key()}")
        for qi, q in enumerate(phase2_core_qs, start=1):
            print(f"[PHASE2-FULLSET]   q {qi}/{len(phase2_core_qs)} -> Q={q}")
            for img in imgs:
                run_dir = out_root / "phase2_core" / cfg.key() / f"q{q:03d}" / img.stem
                row = _run_eval_once(
                    python_exe=sys.executable,
                    repo_root=repo_root,
                    image=img,
                    quality=q,
                    out_dir=run_dir,
                    cfg=cfg,
                )
                phase2_rows.append(row)

    phase2_df = pd.DataFrame(phase2_rows)
    phase2_df.to_csv(out_root / "phase2_core" / "phase2_core_rows.csv", index=False, encoding="utf-8-sig")

    phase2_summary = _dataset_summary(phase2_df)
    phase2_summary.to_csv(out_root / "phase2_core" / "phase2_core_summary.csv", index=False, encoding="utf-8-sig")

    phase2_rank = phase2_summary.copy()
    phase2_rank["rank_score"] = phase2_rank["mean_dPSNR_y"] + 0.3 * phase2_rank["mean_dPSNR_y_edges"] - 1.0 * np.maximum(phase2_rank["mean_dBPP"], 0.0)
    phase2_rank = phase2_rank.sort_values("rank_score", ascending=False)
    phase2_rank.to_csv(out_root / "phase2_core" / "phase2_core_ranked.csv", index=False, encoding="utf-8-sig")

    _plot_dataset_rd(phase2_df, out_root / "phase2_core" / "plots", "core")

    if args.skip_phase2_fullq:
        meta = {
            "phase1_image": str(phase1_img),
            "dataset_dir": str(dataset_dir),
            "n_dataset_images": int(len(imgs)),
            "n_subset_images": int(len(imgs_subset)),
            "phase1_qs": phase1_qs,
            "phase2_core_qs": phase2_core_qs,
            "phase1_candidates": int(len(candidates)),
            "phase1_selected": int(len(selected_cfgs)),
            "phase2_core_promoted": int(len(core_cfgs)),
            "phase2_fullq_skipped": True,
        }
        with (out_root / "run_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print("[DONE] core phase2 outputs:", out_root)
        return

    topk = max(1, int(args.phase2_topk_fullq))
    top_cfg_keys = phase2_rank["config_key"].head(topk).astype(str).tolist()
    top_cfgs = [c for c in core_cfgs if c.key() in set(top_cfg_keys)]

    print(f"[PHASE2-FULLQ] top configs: {len(top_cfgs)}, q(full): {phase2_full_qs}")
    phase2_full_rows = []
    for ci, cfg in enumerate(top_cfgs, start=1):
        print(f"[PHASE2-FULLQ] cfg {ci}/{len(top_cfgs)} {cfg.key()}")
        for qi, q in enumerate(phase2_full_qs, start=1):
            print(f"[PHASE2-FULLQ]   q {qi}/{len(phase2_full_qs)} -> Q={q}")
            for img in imgs:
                run_dir = out_root / "phase2_fullq" / cfg.key() / f"q{q:03d}" / img.stem
                row = _run_eval_once(
                    python_exe=sys.executable,
                    repo_root=repo_root,
                    image=img,
                    quality=q,
                    out_dir=run_dir,
                    cfg=cfg,
                )
                phase2_full_rows.append(row)

    phase2_full_df = pd.DataFrame(phase2_full_rows)
    phase2_full_df.to_csv(out_root / "phase2_fullq" / "phase2_fullq_rows.csv", index=False, encoding="utf-8-sig")

    phase2_full_summary = _dataset_summary(phase2_full_df)
    phase2_full_summary.to_csv(out_root / "phase2_fullq" / "phase2_fullq_summary.csv", index=False, encoding="utf-8-sig")

    _plot_dataset_rd(phase2_full_df, out_root / "phase2_fullq" / "plots", "fullq")

    # Final recommendations.
    rec_src = phase2_full_summary if not phase2_full_summary.empty else phase2_summary
    rec = rec_src.copy()
    rec["score_default"] = rec["mean_dPSNR_y"] + 0.3 * rec["mean_dPSNR_y_edges"] - 1.0 * np.maximum(rec["mean_dBPP"], 0.0)

    # Require both effectiveness and differentiation before emitting 3-tier recommendations.
    if rec.empty:
        rec_df = pd.DataFrame(
            [
                {
                    "recommendation_type": "no_valid_recommendation",
                    "reason": "No tested candidates available in recommendation stage",
                }
            ]
        )
    else:
        rec = rec.sort_values(["score_default", "mean_dPSNR_y", "mean_dBPP"], ascending=[False, False, True]).reset_index(drop=True)
        positive_mask = (rec["mean_dPSNR_y"] > 0.0) & (rec["mean_dBPP"] <= 0.0)
        positive = rec[positive_mask].copy()

        differentiable = False
        if len(rec) >= 2:
            s0 = float(rec.iloc[0]["score_default"])
            s1 = float(rec.iloc[1]["score_default"])
            differentiable = abs(s0 - s1) >= 1e-4

        if positive.empty or not differentiable:
            reason = "No positive-gain candidate"
            if positive.empty and not differentiable:
                reason = "No positive-gain candidate and no meaningful ranking separation"
            elif not differentiable:
                reason = "Ranking separation too small among tested candidates"
            rec_df = pd.DataFrame(
                [
                    {
                        "recommendation_type": "no_valid_recommendation",
                        "reason": reason,
                        "tested_candidates": int(len(rec)),
                        "top_score_default": float(rec.iloc[0]["score_default"]),
                        "top_mean_dBPP": float(rec.iloc[0]["mean_dBPP"]),
                        "top_mean_dPSNR_y": float(rec.iloc[0]["mean_dPSNR_y"]),
                    }
                ]
            )
        else:
            rec_default = positive.sort_values(["score_default", "worst20_mean_dPSNR_y_edges"], ascending=[False, False]).head(1)
            rec_quality = positive.sort_values(["mean_dPSNR_y", "mean_dPSNR_y_edges", "mean_dBPP"], ascending=[False, False, True]).head(1)
            rec_bitrate = positive.sort_values(["mean_dBPP", "mean_dPSNR_y"], ascending=[True, False]).head(1)

            rec_rows = []
            if not rec_default.empty:
                x = rec_default.iloc[0].to_dict()
                x["recommendation_type"] = "default_mainline_stable"
                rec_rows.append(x)
            if not rec_quality.empty:
                x = rec_quality.iloc[0].to_dict()
                x["recommendation_type"] = "quality_priority"
                rec_rows.append(x)
            if not rec_bitrate.empty:
                x = rec_bitrate.iloc[0].to_dict()
                x["recommendation_type"] = "bitrate_priority"
                rec_rows.append(x)

            rec_df = pd.DataFrame(rec_rows)

    rec_df.to_csv(out_root / "final_recommendations.csv", index=False, encoding="utf-8-sig")

    # Sensitivity proxy from phase1 filtered data.
    if not phase1_keep.empty:
        sens_rows = []
        for fam, g in phase1_keep.groupby("family"):
            for p in ["dir_ratio_thresh", "grad_consist_thresh", "edge_thresh", "none_fallback_thresh", "edge_reject_thresh", "edge_consistency_thresh", "linear_clip"]:
                if p not in g.columns:
                    continue
                vv = g[p].astype(float)
                if float(vv.max() - vv.min()) < 1e-12:
                    continue
                corr = float(np.corrcoef(vv.to_numpy(), g["dPSNR_y"].to_numpy())[0, 1])
                sens_rows.append({"family": fam, "param": p, "corr_with_dPSNR_y": corr})
        sens_df = pd.DataFrame(sens_rows)
        sens_df.to_csv(out_root / "phase1" / "phase1_param_sensitivity.csv", index=False, encoding="utf-8-sig")

    meta = {
        "phase1_image": str(phase1_img),
        "dataset_dir": str(dataset_dir),
        "n_dataset_images": int(len(imgs)),
        "n_subset_images": int(len(imgs_subset)),
        "phase1_qs": phase1_qs,
        "phase2_core_qs": phase2_core_qs,
        "phase2_full_qs": phase2_full_qs,
        "phase1_candidates": int(len(candidates)),
        "phase1_selected": int(len(selected_cfgs)),
        "phase2_core_promoted": int(len(core_cfgs)),
        "phase2_fullq_configs": int(len(top_cfgs)),
    }
    with (out_root / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[DONE] outputs:", out_root)


if __name__ == "__main__":
    main()
