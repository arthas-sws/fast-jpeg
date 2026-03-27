# check_ff_stuffing_jpg.py
import sys

def main(path: str):
    data = open(path, "rb").read()
    sos = data.find(b"\xFF\xDA")
    if sos < 0:
        print("No SOS")
        return
    # SOS length
    seglen = int.from_bytes(data[sos+2:sos+4], "big")
    scan_start = sos + 2 + seglen
    eoi = data.find(b"\xFF\xD9", scan_start)
    if eoi < 0:
        print("No EOI")
        return
    scan = data[scan_start:eoi]

    bad = []
    i = 0
    n = len(scan)
    while i < n - 1:
        if scan[i] == 0xFF:
            nxt = scan[i+1]
            # valid stuffed: FF 00
            # valid restart markers inside scan: FF D0..D7 (optional)
            if nxt == 0x00 or (0xD0 <= nxt <= 0xD7):
                i += 2
                continue
            bad.append((i, nxt))
        i += 1

    print("scan bytes:", len(scan))
    print("bad FF positions:", len(bad))
    if bad:
        print("first 10 bad:", bad[:10])

if __name__ == "__main__":
    main(sys.argv[1])