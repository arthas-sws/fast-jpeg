import argparse
from pathlib import Path
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def read_list(txt_path: Path):
    """
    读取 txt：一行一个路径。
    自动忽略空行、分组标记行（如 'png'/'bmp'）、以及不以图片后缀结尾的行。
    同时对重复路径做去重（保留首次出现）。
    """
    seen = set()
    paths = []

    with txt_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip().strip('"').strip("'")
            if not s:
                continue

            # 兼容 txt 里出现的 "png"/"bmp" 这种分组标记
            lower = s.lower()
            if lower in {"png", "bmp", "jpg", "jpeg", "webp", "tif", "tiff"}:
                continue

            suf = Path(s).suffix.lower()
            if suf not in IMG_EXTS:
                continue

            # Windows 路径大小写不敏感：用 lower 做去重 key
            key = lower
            if key in seen:
                continue
            seen.add(key)
            paths.append(s)

    return paths


def tile_one_image(img_path: Path, out_dir: Path, tile: int, idx_start: int, force_ext: str | None):
    """
    不补边：只裁整块 tile x tile，不足的直接丢弃。
    不重叠：按 tile 步长切。
    数字命名：全局递增 idx。
    """
    with Image.open(img_path) as img:
        w, h = img.size
        cols = w // tile
        rows = h // tile
        if cols == 0 or rows == 0:
            return idx_start, 0

        n = 0
        for r in range(rows):
            y0 = r * tile
            y1 = y0 + tile
            for c in range(cols):
                x0 = c * tile
                x1 = x0 + tile
                patch = img.crop((x0, y0, x1, y1))

                # 输出后缀：默认保持原图后缀；也可以强制统一 ext
                ext = force_ext if force_ext is not None else img_path.suffix.lower()
                out_name = f"{idx_start:08d}{ext}"
                patch.save(out_dir / out_name)

                idx_start += 1
                n += 1

        return idx_start, n


def main():
    ap = argparse.ArgumentParser(
        description="Cut images listed in a txt into 512x512 tiles. No padding. Drop incomplete tiles. Numeric filenames."
    )
    ap.add_argument("--list", required=True, help="txt path: one image path per line")
    ap.add_argument("--output", required=True, help="output folder for tiles")
    ap.add_argument("--tile", type=int, default=512, help="tile size (default 512)")
    ap.add_argument("--start", type=int, default=1, help="start index for numeric naming (default 1)")
    ap.add_argument("--ext", default="keep",
                    help="output extension: keep | .png | .bmp | .jpg ... (default keep = keep original)")
    ap.add_argument("--skip_missing", action="store_true", help="skip missing files (default: true behavior is also skip but prints warning)")
    args = ap.parse_args()

    list_path = Path(args.list).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    force_ext = None
    if args.ext.lower() != "keep":
        force_ext = args.ext if args.ext.startswith(".") else "." + args.ext
        force_ext = force_ext.lower()

    items = read_list(list_path)
    print(f"[LIST] {list_path} -> {len(items)} unique image paths")

    idx = args.start
    total_tiles = 0
    total_imgs = 0
    missing = 0

    for s in items:
        p = Path(s)
        if not p.exists():
            print(f"[MISS] {p}")
            missing += 1
            continue

        idx, n = tile_one_image(p, out_dir, args.tile, idx, force_ext)
        print(f"[OK] {p} -> {n} tiles")
        total_tiles += n
        total_imgs += 1

    print("\nDone.")
    print(f"  images_processed = {total_imgs}")
    print(f"  tiles_written    = {total_tiles}")
    print(f"  missing_images   = {missing}")
    print(f"  output_dir       = {out_dir}")


if __name__ == "__main__":
    main()