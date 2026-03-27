# check_dc_basis.py
import argparse
import json
import math
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np


def cos_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a = a.astype(np.float64).reshape(-1)
    b = b.astype(np.float64).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def analyze_T(T: np.ndarray) -> dict:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (8, 8):
        return {"ok": False, "reason": f"shape {T.shape} != (8,8)"}

    ones = np.ones(8, dtype=np.float64) / math.sqrt(8.0)

    # Similarity of row 0 with constant basis
    row0 = T[0, :]
    sim_row0 = cos_sim(row0, ones)

    # Best matching row to constant basis (by abs cosine)
    sims = [cos_sim(T[i, :], ones) for i in range(8)]
    best_i = int(np.nanargmax(np.abs(np.array(sims, dtype=np.float64))))
    best_sim = float(sims[best_i])

    # Row norms
    row_norms = np.linalg.norm(T, axis=1)

    # Condition number
    try:
        cond = float(np.linalg.cond(T))
    except Exception:
        cond = float("nan")

    # Orthogonality check: T * T^T should be close to I if rows are orthonormal
    G = T @ T.T
    I = np.eye(8, dtype=np.float64)
    ortho_err_fro = float(np.linalg.norm(G - I, ord="fro"))

    return {
        "ok": True,
        "sim_row0_const": sim_row0,
        "best_row_idx_const": best_i,
        "best_row_sim_const": best_sim,
        "row_sims_const": sims,
        "row_norms": row_norms.tolist(),
        "cond": cond,
        "ortho_err_fro": ortho_err_fro,
    }


def load_T(path: Path) -> np.ndarray:
    return np.load(str(path))


def find_kernel_dirs(kernels_dir: Path) -> List[Path]:
    if not kernels_dir.exists():
        return []
    return sorted([p for p in kernels_dir.iterdir() if p.is_dir()])


def pretty_one(name: str, a: dict) -> str:
    if not a.get("ok", False):
        return f"{name}: [BAD] {a.get('reason')}"
    sim0 = a["sim_row0_const"]
    best_i = a["best_row_idx_const"]
    best_sim = a["best_row_sim_const"]
    cond = a["cond"]
    ortho = a["ortho_err_fro"]
    rn = a["row_norms"]

    # Helpful flags
    flags = []
    if abs(sim0) < 0.95:
        flags.append("row0_not_const")
    if best_i != 0 and abs(best_sim) > abs(sim0) + 1e-6:
        flags.append(f"suggest_swap0<-{best_i}")
    if cond > 10:
        flags.append("ill_conditioned")
    if ortho > 1.0:
        flags.append("not_orthonormal_rows")
    if (max(rn) / (min(rn) + 1e-12)) > 3.0:
        flags.append("row_norms_spread")

    flag_str = (" | " + ",".join(flags)) if flags else ""
    return (
        f"{name}: sim(row0,const)={sim0:+.4f}, best_row={best_i} (sim={best_sim:+.4f}), "
        f"cond={cond:.2f}, ortho_err={ortho:.3f}{flag_str}"
    )


def main():
    ap = argparse.ArgumentParser("Check DC (constant) basis property of learned 8x8 transform kernels.")
    ap.add_argument("--kernels_dir", default=None, help="Directory containing kernel subdirs with T_h.npy/T_v.npy.")
    ap.add_argument("--th", default=None, help="Path to a single T_h.npy (optional).")
    ap.add_argument("--tv", default=None, help="Path to a single T_v.npy (optional).")
    ap.add_argument("--dump_json", action="store_true", help="Dump full analysis as JSON next to each kernel dir.")
    args = ap.parse_args()

    # Case 1: single files
    if args.th or args.tv:
        if not (args.th and args.tv):
            raise SystemExit("If using --th/--tv, provide BOTH.")
        th_p = Path(args.th)
        tv_p = Path(args.tv)
        Th = load_T(th_p)
        Tv = load_T(tv_p)
        ah = analyze_T(Th)
        av = analyze_T(Tv)
        print(pretty_one("T_h", ah))
        print(pretty_one("T_v", av))
        return

    # Case 2: kernels_dir
    if not args.kernels_dir:
        raise SystemExit("Provide --kernels_dir, or --th/--tv.")
    kd = Path(args.kernels_dir)
    dirs = find_kernel_dirs(kd)
    if not dirs:
        raise SystemExit(f"No kernel subdirs found under: {kd}")

    for d in dirs:
        th = d / "T_h.npy"
        tv = d / "T_v.npy"
        meta = d / "train_meta.json"
        if not (th.exists() and tv.exists()):
            continue

        tag = d.name
        if meta.exists():
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                tag = str(m.get("tag", d.name))
            except Exception:
                pass

        Th = load_T(th)
        Tv = load_T(tv)
        ah = analyze_T(Th)
        av = analyze_T(Tv)

        print(f"\n== {tag}  ({d}) ==")
        print(pretty_one("T_h", ah))
        print(pretty_one("T_v", av))

        if args.dump_json:
            out = d / "dc_basis_check.json"
            out.write_text(
                json.dumps({"tag": tag, "dir": str(d), "T_h": ah, "T_v": av}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    print("\n[HINT] Good DC basis: sim(row0,const) close to +1 or -1 (e.g., |sim|>=0.98).")
    print("[HINT] If best_row != 0 with high |sim|, consider swapping that row to index 0 before encoding.")


if __name__ == "__main__":
    main()