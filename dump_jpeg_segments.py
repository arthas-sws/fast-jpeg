def read_u16be(b, i):
    return (b[i] << 8) | b[i+1]

def dump(path):
    b = open(path, "rb").read()
    assert b[:2] == b"\xff\xd8"
    i = 2
    print("\n====", path, "====")

    while i < len(b):
        if b[i] != 0xFF:
            # scan data: skip until next marker (handle FF00 stuffing)
            j = i
            while j + 1 < len(b):
                if b[j] == 0xFF and b[j+1] not in (0x00, 0xFF):
                    break
                j += 1
            print("SCAN_DATA bytes:", j - i)
            i = j
            continue

        while i < len(b) and b[i] == 0xFF:
            i += 1
        if i >= len(b):
            break
        m = b[i]; i += 1
        marker = 0xFF00 | m

        if marker == 0xFFD9:
            print("EOI")
            break

        if marker == 0xFFDA:  # SOS
            L = read_u16be(b, i); i += 2
            seg = b[i:i+L-2]; i += L-2
            n = seg[0]
            print(f"SOS L={L} ncomp={n}")
            k = 1
            for _ in range(n):
                cid = seg[k]; tdta = seg[k+1]; k += 2
                td = (tdta >> 4) & 0xF
                ta = tdta & 0xF
                print(f"  comp cid={cid} DCtbl={td} ACtbl={ta}")
            Ss, Se, AhAl = seg[k], seg[k+1], seg[k+2]
            print(f"  Ss={Ss} Se={Se} AhAl={AhAl}")
            continue

        # standalone markers
        if marker in (0xFFD0,0xFFD1,0xFFD2,0xFFD3,0xFFD4,0xFFD5,0xFFD6,0xFFD7):
            print("RST", hex(marker))
            continue

        L = read_u16be(b, i); i += 2
        seg = b[i:i+L-2]; i += L-2

        if marker == 0xFFC0:  # SOF0
            p = seg[0]
            h = read_u16be(seg, 1)
            w = read_u16be(seg, 3)
            n = seg[5]
            print(f"SOF0 L={L} P={p} W={w} H={h} N={n}")
            k = 6
            for _ in range(n):
                cid = seg[k]; hv = seg[k+1]; tq = seg[k+2]; k += 3
                print(f"  comp cid={cid} H={hv>>4} V={hv&0xF} Tq={tq}")
        elif marker == 0xFFDB:
            print(f"DQT L={L}")
        elif marker == 0xFFC4:
            print(f"DHT L={L}")
            k = 0
            while k < len(seg):
                tc_th = seg[k]; k += 1
                tc = (tc_th >> 4) & 0xF
                th = tc_th & 0xF
                Li = seg[k:k+16]; k += 16
                nvals = sum(Li)
                k += nvals
                print(f"  table class={'DC' if tc==0 else 'AC'} id={th} nvals={nvals}")
        else:
            print(f"MARKER {hex(marker)} L={L}")

if __name__ == "__main__":
    dump(r"outputs/out_dct_fixed.jpg")