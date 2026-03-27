import os
import time
import numpy as np
from PIL import Image

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return 99.0
    return 10.0 * np.log10((255.0 ** 2) / mse)

def stat(p):
    ap = os.path.abspath(p)
    st = os.stat(ap)
    return ap, time.ctime(st.st_mtime), st.st_size

def main():
    out_jpg = r"outputs/out_dct_fixed.jpg"
    rec_png = r"outputs/rec_dct_fixed.png"
    inp_png = r"outputs/input_rgb.png"

    for p in [out_jpg, rec_png, inp_png]:
        ap, mt, sz = stat(p)
        print(f"[FILE] {p}")
        print(f"       abs={ap}")
        print(f"       mtime={mt}")
        print(f"       size={sz} bytes")

    a = np.array(Image.open(out_jpg).convert("RGB"))
    b = np.array(Image.open(rec_png).convert("RGB"))
    c = np.array(Image.open(inp_png).convert("RGB"))

    print("\nPillow(out) vs Our(rec):")
    print("  max_abs =", np.max(np.abs(a.astype(np.int16) - b.astype(np.int16))))
    print("  PSNR    =", psnr(a, b))

    print("\nPillow(out) vs Input:")
    print("  PSNR    =", psnr(a, c))

    print("\nOur(rec) vs Input:")
    print("  PSNR    =", psnr(b, c))

    Image.fromarray(a).save(r"outputs/pillow_decoded_out_dct_fixed.png")
    print("\nSaved outputs/pillow_decoded_out_dct_fixed.png")

if __name__ == "__main__":
    main()