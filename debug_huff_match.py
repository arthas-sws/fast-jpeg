import os
from decoder.jpeg_parser import parse_jpeg_bitstream
from util import huffman_tables
from encoder.huffman_canonical import canonicalize_huffman_tables

def main():
    jpg_path = r"outputs/out_dct_fixed.jpg"
    b = open(jpg_path, "rb").read()

    # 1) 从 JPG 解析 DHT，得到“标准解码器会重建的 canonical 表”
    parse_result = parse_jpeg_bitstream(b)
    if len(parse_result) == 4:
        _, _, _, huff_from_jpg = parse_result
    elif len(parse_result) == 5:
        _, _, _, huff_from_jpg, _ = parse_result
    else:
        raise RuntimeError(f"parse_jpeg_bitstream returned len={len(parse_result)}, expected 4 or 5")

    # 2) 构造你 encode 里使用的 fixed_tables，并 canonicalize（应当与 DHT 完全一致）
    fixed_tables = {
        "DC_Y": huffman_tables.DC_Y,
        "AC_Y": huffman_tables.AC_Y,
        "DC_CbCr": huffman_tables.DC_CbCr,
        "AC_CbCr": huffman_tables.AC_CbCr,
    }
    canon_expected = canonicalize_huffman_tables(fixed_tables)

    # 3) 逐表逐 symbol 对比
    ok = True
    for name in ["DC_Y", "AC_Y", "DC_CbCr", "AC_CbCr"]:
        a = canon_expected[name]
        b = huff_from_jpg[name]

        # 先比 key 集合
        if set(a.keys()) != set(b.keys()):
            ok = False
            print(f"[MISMATCH] {name}: key set differs. expected={len(a)} got={len(b)}")
            print("  missing in jpg:", sorted(set(a.keys()) - set(b.keys()))[:20])
            print("  extra in jpg:", sorted(set(b.keys()) - set(a.keys()))[:20])
            continue

        # 再比 bitstring
        for sym in sorted(a.keys()):
            if a[sym] != b[sym]:
                ok = False
                print(f"[MISMATCH] {name}: sym={sym} expected={a[sym]} got={b[sym]}")
                break
        if ok:
            print(f"[OK] {name} matches exactly.")

    print("\nFINAL:", "ALL MATCH ✅" if ok else "NOT MATCH ❌")

if __name__ == "__main__":
    main()
