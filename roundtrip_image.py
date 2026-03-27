import os
import numpy as np
from PIL import Image

from encoder.encode import encode
from decoder.decode import decode
from util.encoding_stages import STAGE_JPEG
from util import EncodingResult

def main():
    # ====== 你改这里：输入图片路径 ======
    in_path = "input.png"   # 支持 jpg/png/bmp
    out_jpg = "out_roundtrip.jpg"
    out_rec = "rec_roundtrip.png"

    # ====== 读图并转 YCbCr ======
    img = Image.open(in_path).convert("RGB")
    W, H = img.size
    ycbcr = img.convert("YCbCr")
    ycbcr_np = np.asarray(ycbcr, dtype=np.float64)
    y = ycbcr_np[..., 0]
    cb = ycbcr_np[..., 1]
    cr = ycbcr_np[..., 2]

    # ====== Encode ======
    enc = encode(
        y_channel=y, cb_channel=cb, cr_channel=cr,
        img_width=W, img_height=H,
        last_encoding_stage=STAGE_JPEG,
        verbose=False
    )

    with open(out_jpg, "wb") as f:
        f.write(enc.jpeg_bitstream)
    print(f"[WROTE] {out_jpg} bytes={len(enc.jpeg_bitstream)}")

    # ====== Decode ======
    er = EncodingResult(img_width=W, img_height=H)
    er.jpeg_bitstream = enc.jpeg_bitstream
    ycbcr_rec = decode(er, STAGE_JPEG)  # float64, shape (H,W,3)

    # clip + uint8
    ycbcr_rec_u8 = np.clip(ycbcr_rec, 0, 255).astype(np.uint8)
    rec_img = Image.fromarray(ycbcr_rec_u8, mode="YCbCr").convert("RGB")
    rec_img.save(out_rec)
    print(f"[WROTE] {out_rec}")

if __name__ == "__main__":
    # 你可以在这里设置环境变量，或者在 PowerShell 里设置
    # os.environ["FASTJPEG_TRANSFORM_MODE"] = "scc"
    # os.environ["FASTJPEG_T_PATH"] = "T_scc.npy"
    # os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1"
    main()