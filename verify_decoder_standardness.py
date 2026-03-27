import numpy as np
from PIL import Image

def psnr(a,b):
    a=a.astype(np.float64); b=b.astype(np.float64)
    mse=np.mean((a-b)**2)
    if mse==0: return 99.0
    return 10*np.log10(255*255/mse)

def main():
    from decoder.decode import decode
    from util.encoding_stages import STAGE_JPEG
    from util import EncodingResult

    # 1) Pillow 读取 out_jpg 并“重新保存”为标准 JPEG
    out_jpg = r"outputs/out_dct_fixed.jpg"
    im = Image.open(out_jpg).convert("RGB")
    im.save(
    r"outputs/out_dct_fixed_pillow_rewrite.jpg",
    format="JPEG",
    quality=95,
    subsampling=0,   # 关键：强制 4:4:4
    optimize=False
    )

    # 2) 用我们自己的 decoder 去解 Pillow 重写后的 JPEG
    b = open(r"outputs/out_dct_fixed_pillow_rewrite.jpg", "rb").read()
    # 构造 EncodingResult 只塞 jpeg_bitstream，尺寸要正确
    # 512x512 你这里是固定；如果不是请改
    er = EncodingResult(img_width=512, img_height=512)
    er.jpeg_bitstream = b
    ycbcr = decode(er, STAGE_JPEG)  # 这会走 parse_jpeg_bitstream + 解码链路
    rec = Image.fromarray(ycbcr.astype(np.uint8), "YCbCr").convert("RGB")
    rec.save(r"outputs/rec_from_pillow_rewrite.png")

    # 3) 跟 input 比较一下
    inp = np.array(Image.open(r"outputs/input_rgb.png").convert("RGB"))
    rec_np = np.array(rec)
    print("PSNR(rec_from_pillow_rewrite vs input) =", psnr(rec_np, inp))

if __name__ == "__main__":
    main()