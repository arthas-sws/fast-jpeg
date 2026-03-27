import os
import numpy as np
from PIL import Image

from encoder.encode import encode
from decoder.decode import decode
from util.encoding_stages import STAGE_JPEG
from util import EncodingResult

def rgb_to_ycbcr_np(rgb_u8: np.ndarray):
    img = Image.fromarray(rgb_u8).convert("YCbCr")
    ycbcr = np.array(img, dtype=np.float32)
    return ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]


    os.environ["FASTJPEG_TRANSFORM_MODE"] = mode
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1" if adaptive else "0"
    os.environ["FASTJPEG_PRINT_HUFF_STATS"] = "0"
    os.environ.setdefault("FASTJPEG_T_PATH", "T_scc.npy")

    H, W = 256, 256
    rgb = (np.random.rand(H, W, 3) * 255).astype(np.uint8)
    y, cb, cr = rgb_to_ycbcr_np(rgb)

    enc = encode(
        y_channel=y, cb_channel=cb, cr_channel=cr,
        img_width=W, img_height=H,
        last_encoding_stage=STAGE_JPEG,
        verbose=False
    )

    # decoder 输入
    er = EncodingResult(img_width=W, img_height=H)
    er.jpeg_bitstream = enc.jpeg_bitstream
    ycbcr_rec = decode(er, STAGE_JPEG)
    with open("out_adapt_dct.jpg", "wb") as f:
        f.write(enc.jpeg_bitstream)
    tag = "ADAPT" if adaptive else "FIXED"
    print(f"[OK] {tag} mode={mode} jpeg_bytes={len(enc.jpeg_bitstream)} rec={ycbcr_rec.shape} {ycbcr_rec.dtype}")


def one_roundtrip(mode: str, adaptive: bool):
    os.environ["FASTJPEG_TRANSFORM_MODE"] = mode
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1" if adaptive else "0"
    os.environ["FASTJPEG_PRINT_HUFF_STATS"] = "0"
    os.environ.setdefault("FASTJPEG_T_PATH", "T_scc.npy")

    H, W = 256, 256
    rgb = (np.random.rand(H, W, 3) * 255).astype(np.uint8)
    y, cb, cr = rgb_to_ycbcr_np(rgb)

    enc = encode(
        y_channel=y, cb_channel=cb, cr_channel=cr,
        img_width=W, img_height=H,
        last_encoding_stage=STAGE_JPEG,
        verbose=False
    )

    tag = "ADAPT" if adaptive else "FIXED"
    out_path = f"out_{tag.lower()}_{mode}.jpg"
    with open(out_path, "wb") as f:
        f.write(enc.jpeg_bitstream)
    print(f"[WROTE] {out_path} bytes={len(enc.jpeg_bitstream)}")

    # decoder 输入
    er = EncodingResult(img_width=W, img_height=H)
    er.jpeg_bitstream = enc.jpeg_bitstream

    ycbcr_rec = decode(er, STAGE_JPEG)
    print(f"[OK] {tag} mode={mode} rec={ycbcr_rec.shape} {ycbcr_rec.dtype}")
    
def main():
    # 先跑固定表对照（可选）
    one_roundtrip("dct", adaptive=False)
    one_roundtrip("hadamard", adaptive=False)

    # 再跑自适应（目标）
    one_roundtrip("dct", adaptive=True)
    one_roundtrip("hadamard", adaptive=True)

if __name__ == "__main__":
    main()