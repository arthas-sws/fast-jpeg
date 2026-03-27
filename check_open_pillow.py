from PIL import Image

p = r"outputs/out_dct_fixed_revscan.jpg"
im = Image.open(p)
im.load()
print("OK", im.format, im.mode, im.size)