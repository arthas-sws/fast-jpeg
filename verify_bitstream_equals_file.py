import hashlib

def md5(x: bytes) -> str:
    return hashlib.md5(x).hexdigest()

def main():
    from encoder.encode import encode
    from util.encoding_stages import STAGE_JPEG
    from PIL import Image
    import numpy as np

    # 读 input（和 compare_one_image 用同一张图/路径更好；这里用 outputs/input_rgb.png 举例）
    inp = Image.open(r"outputs/input_rgb.png").convert("YCbCr")
    ycbcr = np.array(inp)
    y = ycbcr[...,0]
    cb = ycbcr[...,1]
    cr = ycbcr[...,2]
    h, w = y.shape

    res = encode(y, cb, cr, w, h, last_encoding_stage=STAGE_JPEG, verbose=False)
    bs = res.jpeg_bitstream
    print("in-mem jpeg_bitstream md5:", md5(bs), "len=", len(bs))

    file_path = r"outputs/out_dct_fixed.jpg"
    fb = open(file_path, "rb").read()
    print("file out_dct_fixed.jpg md5:", md5(fb), "len=", len(fb))

    print("EQUAL?", bs == fb)

if __name__ == "__main__":
    main()