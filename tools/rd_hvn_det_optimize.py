from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def _to_float(v) -> float:
	try:
		if v is None:
			return float("nan")
		return float(v)
	except Exception:
		return float("nan")


def _parse_int_list(text: str) -> list[int]:
	out: list[int] = []
	for tok in str(text).split(","):
		tok = tok.strip()
		if not tok:
			continue
		out.append(int(tok))
	if not out:
		raise ValueError("Empty integer list")
	return out


def _read_csv(path: Path) -> list[dict[str, str]]:
	with path.open("r", encoding="utf-8-sig", newline="") as f:
		return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8-sig", newline="") as f:
		w = csv.DictWriter(f, fieldnames=fields)
		w.writeheader()
		for r in rows:
			w.writerow({k: r.get(k, "") for k in fields})


def _mean(rows: list[dict[str, str]], key: str) -> float:
	vals = [_to_float(r.get(key)) for r in rows]
	vals = [v for v in vals if v == v]
	if not vals:
		return float("nan")
	return float(sum(vals) / len(vals))


def _max(rows: list[dict[str, str]], key: str) -> float:
	vals = [_to_float(r.get(key)) for r in rows]
	vals = [v for v in vals if v == v]
	if not vals:
		return float("nan")
	return float(max(vals))


def _run_scan(
	*,
	repo_root: Path,
	outdir: Path,
	image: str,
	q_start: int,
	q_end: int,
	q_step: int,
	pred_variant: str,
	pred_selector: str,
	lshape_t: int,
	pred_gate: float,
	residual_qscale: float,
	adaptive_huffman: int,
	hvn_gate_variant: str,
	hvn_grad_consist_thresh: float,
	hvn_edge_thresh: float,
	hvn_predictor_variant: str,
	hvn_linear_clip: float,
	edge_pixel_thresh: float,
	edge_dir_margin: float,
) -> Path:
	cmd = [
		sys.executable,
		"tools/rd_hvn_det_scan.py",
		"--image",
		str(image),
		"--outdir",
		str(outdir),
		"--q_start",
		str(int(q_start)),
		"--q_end",
		str(int(q_end)),
		"--q_step",
		str(int(q_step)),
		"--pred_selector",
		str(pred_selector),
		"--lshape_t",
		str(int(lshape_t)),
		"--pred_gate",
		str(float(pred_gate)),
		"--residual_qscale",
		str(float(residual_qscale)),
		"--adaptive_huffman",
		str(int(adaptive_huffman)),
		"--pred_variant",
		str(pred_variant),
		"--hvn_gate_variant",
		str(hvn_gate_variant),
		"--hvn_grad_consist_thresh",
		str(float(hvn_grad_consist_thresh)),
		"--hvn_edge_thresh",
		str(float(hvn_edge_thresh)),
		"--hvn_predictor_variant",
		str(hvn_predictor_variant),
		"--hvn_linear_clip",
		str(float(hvn_linear_clip)),
		"--edge_pixel_thresh",
		str(float(edge_pixel_thresh)),
		"--edge_dir_margin",
		str(float(edge_dir_margin)),
	]
	subprocess.run(cmd, cwd=str(repo_root), check=True)
	return outdir / "rd_hvn_det_scan.csv"


def main() -> None:
	ap = argparse.ArgumentParser("Screen hvn_det gate/predictor variants and run full-Q for best combo")
	ap.add_argument("--image", default="test-img/screen.jpg")
	ap.add_argument("--outdir", required=True)
	ap.add_argument("--pred_variant", default="hvn_det_nostream", choices=["hvn_det", "hvn_det_nostream"])
	ap.add_argument("--pred_selector", default="lshape", choices=["diff", "lshape"])
	ap.add_argument("--lshape_t", type=int, default=3)
	ap.add_argument("--pred_gate", type=float, default=2.0)
	ap.add_argument("--residual_qscale", type=float, default=1.0)
	ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1])
	ap.add_argument("--screen_q", default="40,50", help="Comma-separated screening Q list.")
	ap.add_argument("--full_q_start", type=int, default=10)
	ap.add_argument("--full_q_end", type=int, default=100)
	ap.add_argument("--full_q_step", type=int, default=10)
	ap.add_argument("--hvn_gate_variants", default="ratio,grad_consistency,edge_sensitive")
	ap.add_argument("--hvn_predictor_variants", default="copy,mean,linear,grad_clipped")
	ap.add_argument("--hvn_grad_consist_thresh", type=float, default=0.15)
	ap.add_argument("--hvn_edge_thresh", type=float, default=2.0)
	ap.add_argument("--hvn_linear_clip", type=float, default=10.0)
	ap.add_argument("--edge_pixel_thresh", type=float, default=20.0)
	ap.add_argument("--edge_dir_margin", type=float, default=0.15)
	ap.add_argument("--score_w_psnr", type=float, default=0.5)
	ap.add_argument("--score_w_edges", type=float, default=0.25)
	args = ap.parse_args()

	repo_root = Path(__file__).resolve().parents[1]
	outdir = Path(args.outdir)
	outdir.mkdir(parents=True, exist_ok=True)

	screen_q = _parse_int_list(args.screen_q)
	gate_variants = [s.strip() for s in str(args.hvn_gate_variants).split(",") if s.strip()]
	predictor_variants = [s.strip() for s in str(args.hvn_predictor_variants).split(",") if s.strip()]
	if len(gate_variants) < 3:
		raise ValueError("Need at least 3 gate variants")
	if len(predictor_variants) < 4:
		raise ValueError("Need at least 4 predictor variants")

	screen_rows: list[dict] = []
	for gv in gate_variants:
		for pv in predictor_variants:
			tag = f"gate_{gv}__pred_{pv}"
			scan_out = outdir / "screen" / tag
			if len(screen_q) == 1:
				qs, qe, qstep = screen_q[0], screen_q[0], 1
			else:
				qq = sorted(screen_q)
				step = qq[1] - qq[0]
				ok_step = all((qq[i + 1] - qq[i]) == step for i in range(len(qq) - 1))
				if not ok_step:
					# Run each Q separately and merge.
					rows_local: list[dict[str, str]] = []
					for q in qq:
						scan_q_out = scan_out / f"q{q:03d}"
						csv_path = _run_scan(
							repo_root=repo_root,
							outdir=scan_q_out,
							image=str(args.image),
							q_start=int(q),
							q_end=int(q),
							q_step=1,
							pred_variant=str(args.pred_variant),
							pred_selector=str(args.pred_selector),
							lshape_t=int(args.lshape_t),
							pred_gate=float(args.pred_gate),
							residual_qscale=float(args.residual_qscale),
							adaptive_huffman=int(args.adaptive_huffman),
							hvn_gate_variant=str(gv),
							hvn_grad_consist_thresh=float(args.hvn_grad_consist_thresh),
							hvn_edge_thresh=float(args.hvn_edge_thresh),
							hvn_predictor_variant=str(pv),
							hvn_linear_clip=float(args.hvn_linear_clip),
							edge_pixel_thresh=float(args.edge_pixel_thresh),
							edge_dir_margin=float(args.edge_dir_margin),
						)
						rows_local.extend(_read_csv(csv_path))
					csv_path = scan_out / "rd_hvn_det_scan.csv"
					_write_csv(csv_path, rows_local, list(rows_local[0].keys()) if rows_local else [])
				else:
					qs, qe, qstep = qq[0], qq[-1], step
					csv_path = _run_scan(
						repo_root=repo_root,
						outdir=scan_out,
						image=str(args.image),
						q_start=int(qs),
						q_end=int(qe),
						q_step=int(qstep),
						pred_variant=str(args.pred_variant),
						pred_selector=str(args.pred_selector),
						lshape_t=int(args.lshape_t),
						pred_gate=float(args.pred_gate),
						residual_qscale=float(args.residual_qscale),
						adaptive_huffman=int(args.adaptive_huffman),
						hvn_gate_variant=str(gv),
						hvn_grad_consist_thresh=float(args.hvn_grad_consist_thresh),
						hvn_edge_thresh=float(args.hvn_edge_thresh),
						hvn_predictor_variant=str(pv),
						hvn_linear_clip=float(args.hvn_linear_clip),
						edge_pixel_thresh=float(args.edge_pixel_thresh),
						edge_dir_margin=float(args.edge_dir_margin),
					)

			rows = _read_csv(csv_path)
			rows = [r for r in rows if int(float(r.get("quality", 0))) in set(screen_q)]
			mean_dbpp = _mean(rows, "dBPP")
			mean_dpsnr = _mean(rows, "dPSNR_y")
			mean_dpsnr_edges = _mean(rows, "dPSNR_y_edges")
			mean_edge_match = _mean(rows, "edge_mode_pref_match_pct")
			max_mismatch = _max(rows, "final_mode_mismatch_rate")
			max_side_bits = _max(rows, "pred_sideinfo_bits")
			score = (-mean_dbpp) + float(args.score_w_psnr) * mean_dpsnr + float(args.score_w_edges) * mean_dpsnr_edges

			screen_rows.append(
				{
					"hvn_gate_variant": gv,
					"hvn_predictor_variant": pv,
					"screen_q": ",".join(str(q) for q in screen_q),
					"n_q": len(rows),
					"mean_dBPP": mean_dbpp,
					"mean_dPSNR_y": mean_dpsnr,
					"mean_dPSNR_y_edges": mean_dpsnr_edges,
					"mean_edge_mode_pref_match_pct": mean_edge_match,
					"max_final_mode_mismatch_rate": max_mismatch,
					"max_pred_sideinfo_bits": max_side_bits,
					"score": score,
					"screen_csv": str(csv_path),
				}
			)

	# Hard constraints first: mismatch==0 and no side-info bits.
	feasible = [
		r
		for r in screen_rows
		if _to_float(r.get("max_final_mode_mismatch_rate")) <= 0.0 and _to_float(r.get("max_pred_sideinfo_bits")) <= 0.0
	]
	ranked = sorted(
		feasible if feasible else screen_rows,
		key=lambda r: (_to_float(r.get("score")) * -1.0, _to_float(r.get("mean_dBPP"))),
	)

	fields = [
		"hvn_gate_variant",
		"hvn_predictor_variant",
		"screen_q",
		"n_q",
		"mean_dBPP",
		"mean_dPSNR_y",
		"mean_dPSNR_y_edges",
		"mean_edge_mode_pref_match_pct",
		"max_final_mode_mismatch_rate",
		"max_pred_sideinfo_bits",
		"score",
		"screen_csv",
	]
	_write_csv(outdir / "screen_ranking.csv", ranked, fields)

	if not ranked:
		raise RuntimeError("No screening results generated")
	best = ranked[0]

	full_csv = _run_scan(
		repo_root=repo_root,
		outdir=outdir / "best_fullq",
		image=str(args.image),
		q_start=int(args.full_q_start),
		q_end=int(args.full_q_end),
		q_step=int(args.full_q_step),
		pred_variant=str(args.pred_variant),
		pred_selector=str(args.pred_selector),
		lshape_t=int(args.lshape_t),
		pred_gate=float(args.pred_gate),
		residual_qscale=float(args.residual_qscale),
		adaptive_huffman=int(args.adaptive_huffman),
		hvn_gate_variant=str(best["hvn_gate_variant"]),
		hvn_grad_consist_thresh=float(args.hvn_grad_consist_thresh),
		hvn_edge_thresh=float(args.hvn_edge_thresh),
		hvn_predictor_variant=str(best["hvn_predictor_variant"]),
		hvn_linear_clip=float(args.hvn_linear_clip),
		edge_pixel_thresh=float(args.edge_pixel_thresh),
		edge_dir_margin=float(args.edge_dir_margin),
	)

	full_rows = _read_csv(full_csv)
	full_summary = {
		"mean_dBPP": _mean(full_rows, "dBPP"),
		"mean_dPSNR_y": _mean(full_rows, "dPSNR_y"),
		"mean_dPSNR_y_edges": _mean(full_rows, "dPSNR_y_edges"),
		"mean_edge_mode_pref_match_pct": _mean(full_rows, "edge_mode_pref_match_pct"),
		"max_final_mode_mismatch_rate": _max(full_rows, "final_mode_mismatch_rate"),
		"max_pred_sideinfo_bits": _max(full_rows, "pred_sideinfo_bits"),
	}

	out = {
		"config": {
			"image": str(args.image),
			"pred_variant": str(args.pred_variant),
			"pred_selector": str(args.pred_selector),
			"lshape_t": int(args.lshape_t),
			"pred_gate": float(args.pred_gate),
			"residual_qscale": float(args.residual_qscale),
			"adaptive_huffman": int(args.adaptive_huffman),
			"screen_q": screen_q,
			"full_q_start": int(args.full_q_start),
			"full_q_end": int(args.full_q_end),
			"full_q_step": int(args.full_q_step),
			"hvn_gate_variants": gate_variants,
			"hvn_predictor_variants": predictor_variants,
			"hvn_grad_consist_thresh": float(args.hvn_grad_consist_thresh),
			"hvn_edge_thresh": float(args.hvn_edge_thresh),
			"hvn_linear_clip": float(args.hvn_linear_clip),
			"edge_pixel_thresh": float(args.edge_pixel_thresh),
			"edge_dir_margin": float(args.edge_dir_margin),
			"score_w_psnr": float(args.score_w_psnr),
			"score_w_edges": float(args.score_w_edges),
		},
		"best_combo": best,
		"best_fullq_csv": str(full_csv),
		"best_fullq_summary": full_summary,
		"screen_ranking_csv": str(outdir / "screen_ranking.csv"),
	}
	with (outdir / "optimization_summary.json").open("w", encoding="utf-8") as f:
		json.dump(out, f, ensure_ascii=False, indent=2)

	print("[OK] wrote", outdir / "screen_ranking.csv")
	print("[OK] wrote", outdir / "optimization_summary.json")
	print("[BEST]", best["hvn_gate_variant"], best["hvn_predictor_variant"], "score=", best["score"])


if __name__ == "__main__":
	main()
