import numpy as np

def build_rev_table():
    t = np.arange(256, dtype=np.uint8)
    # reverse bits in each byte
    rev = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        b = i
        r = 0
        for _ in range(8):
            r = (r << 1) | (b & 1)
            b >>= 1
        rev[i] = r
    return rev

REV = build_rev_table()

def read_u16be(b, i):
    return (b[i] << 8) | b[i+1]

def reverse_scan_bits(jpg_in: str, jpg_out: str):
    b = bytearray(open(jpg_in, "rb").read())
    assert b[0:2] == b"\xff\xd8", "Not a JPEG SOI"

    # locate SOS
    i = 2
    sos_end = None
    while i < len(b):
        if b[i] != 0xFF:
            i += 1
            continue
        # skip fill FFs
        while i < len(b) and b[i] == 0xFF:
            i += 1
        if i >= len(b): break
        marker = b[i]
        i += 1

        if marker == 0xDA:  # SOS
            L = read_u16be(b, i)
            i += 2
            sos_end = i + (L - 2)
            break
        elif marker == 0xD9:  # EOI
            break
        elif 0xD0 <= marker <= 0xD7:
            continue
        else:
            L = read_u16be(b, i)
            i += 2 + (L - 2)

    if sos_end is None:
        raise RuntimeError("SOS not found")

    # scan data is from sos_end until EOI (FFD9)
    scan_start = sos_end

    # find EOI; need to respect byte-stuffing FF00 inside scan
    j = scan_start
    eoi_pos = None
    while j + 1 < len(b):
        if b[j] == 0xFF:
            nxt = b[j + 1]
            if nxt == 0x00:
                j += 2  # stuffed 0xFF
                continue
            if nxt == 0xD9:
                eoi_pos = j
                break
            # could be RST markers in scan; treat as marker boundary
            if 0xD0 <= nxt <= 0xD7:
                j += 2
                continue
            # other marker (unlikely), stop
            eoi_pos = j
            break
        j += 1

    if eoi_pos is None:
        raise RuntimeError("EOI not found")

    # reverse bits byte-wise for scan payload [scan_start:eoi_pos)
    for k in range(scan_start, eoi_pos):
        b[k] = int(REV[b[k]])

    open(jpg_out, "wb").write(b)
    print("Wrote:", jpg_out)

if __name__ == "__main__":
    reverse_scan_bits("outputs/out_dct_fixed.jpg", "outputs/out_dct_fixed_revscan.jpg")