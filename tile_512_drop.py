import argparse
from pathlib import Path
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def iter_images(input_path: Path, recursive: bool = True):
    if input_path.is_file():
        if input_path.suffix.lower() in IMG_EXTS:
            yield input_path
        return

    if recursive:
        for p in input_path.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p
    else:
        for p in input_path.glob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p


def main():
    ap = argparse.ArgumentParser(
        description="Split images into 512x512 tiles. No padding. Drop incomplete tiles. Numeric filenames only."
    )
    ap.add_argument("--input", required=True, help="Input image file or folder")
    ap.add_argument("--output", required=True, help="Output folder")
    ap.add_argument("--tile", type=int, default=512, help="Tile size (default: 512)")
    ap.add_argument("--ext", default=".png", help="Output extension (default: .png). e.g. .png / .jpg")
    ap.add_argument("--start", type=int, default=1, help="Start index for numeric naming (default: 1)")
    ap.add_argument("--no_recursive", action="store_true", help="Do not scan folders recursively")
    args = ap.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tile = args.tile
    ext = args.ext if args.ext.startswith(".") else "." + args.ext
    recursive = not args.no_recursive

    idx = args.start
    total_imgs = 0
    total_tiles = 0

    for img_path in iter_images(in_path, recursive=recursive):
        with Image.open(img_path) as img:
            w, h = img.size

            # 不补边：只取完整的 512 块
            cols = w // tile
            rows = h // tile
            if cols == 0 or rows == 0:
                print(f"[SKIP] {img_path} (size={w}x{h} < {tile})")
                total_imgs += 1
                continue

            n_this = 0
            for r in range(rows):
                y0 = r * tile
                y1 = y0 + tile
                for c in range(cols):
                    x0 = c * tile
                    x1 = x0 + tile

                    patch = img.crop((x0, y0, x1, y1))
                    out_name = f"{idx:08d}{ext}"  # 纯数字命名（带扩展名）
                    patch.save(out_dir / out_name)
                    idx += 1
                    n_this += 1

            print(f"[OK] {img_path} -> {n_this} tiles")
            total_imgs += 1
            total_tiles += n_this

    print(f"\nDone. images={total_imgs}, tiles={total_tiles}, output={out_dir}")


if __name__ == "__main__":
    main()