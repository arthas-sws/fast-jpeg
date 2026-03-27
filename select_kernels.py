import argparse
import json
import shutil
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source kernels dir, e.g. outputs/.../kernels_v3_mapRC")
    ap.add_argument("--dst", required=True, help="dest kernels dir, e.g. outputs/.../kernels_selected")
    ap.add_argument("--keep", required=True, help="comma-separated tags to keep, e.g. k_tf6_tr4,k_tf4_tr4,k_tf2_tr4")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    keep = [k.strip() for k in args.keep.split(",") if k.strip()]
    keep_set = set(keep)

    copied = 0
    for d in sorted([p for p in src.iterdir() if p.is_dir()]):
        meta = d / "train_meta.json"
        th = d / "T_h.npy"
        tv = d / "T_v.npy"
        if not (meta.exists() and th.exists() and tv.exists()):
            continue
        m = json.loads(meta.read_text(encoding="utf-8"))
        tag = str(m.get("tag", d.name))
        if tag not in keep_set:
            continue

        out_d = dst / d.name  # keep folder name stable
        if out_d.exists():
            shutil.rmtree(out_d)
        shutil.copytree(d, out_d)
        copied += 1
        print("[COPY]", tag, "->", out_d)

    print(f"[DONE] copied {copied}/{len(keep)} requested tags")

if __name__ == "__main__":
    main()