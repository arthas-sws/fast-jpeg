# """
# Author: Huy Hiep Nguyen
# Copyright (c) 2026 Huy Hiep Nguyen
# """
# # Use Cython-optimized version
# from .scan_writer_cy import build_scan_bytes_444
# print("USING scan_writer_cy:", build_scan_bytes_444.__module__, build_scan_bytes_444)
"""
Author: Huy Hiep Nguyen
Copyright (c) 2026 Huy Hiep Nguyen

Pure-Python JPEG scan writer (baseline, 4:4:4), MSB-first bitstream.
- Performs byte-stuffing (0xFF -> 0xFF 0x00)
- Pads with 1s to next byte boundary at the end (common JPEG practice)

This is intended as a correctness reference (and can be used in production if speed is OK).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

print("USING PURE PY-*------------------------------ scan_writer.py")

class BitWriter:
    """MSB-first bit writer with JPEG byte stuffing."""
    __slots__ = ("out", "buf", "nbits")

    def __init__(self):
        self.out = bytearray()
        self.buf = 0  # holds up to many bits (Python int, no overflow)
        self.nbits = 0  # number of valid bits currently in buf

    def write_bits(self, code: int, clen: int) -> None:
        """Append 'clen' bits of 'code' (MSB-first)."""
        if clen <= 0:
            return
        # keep only clen LSB bits
        if clen < 64:
            code &= (1 << clen) - 1

        # append
        self.buf = (self.buf << clen) | code
        self.nbits += clen

        # flush full bytes
        while self.nbits >= 8:
            self.nbits -= 8
            b = (self.buf >> self.nbits) & 0xFF
            self.out.append(b)
            if b == 0xFF:
                self.out.append(0x00)

        # keep only remaining bits
        if self.nbits == 0:
            self.buf = 0
        else:
            self.buf &= (1 << self.nbits) - 1

    def flush_one(self) -> None:
        """Pad with 1s to next byte boundary."""
        r = self.nbits & 7
        if r:
            self.write_bits((1 << (8 - r)) - 1, 8 - r)

    def get_bytes(self) -> bytes:
        return bytes(self.out)


def mag_size(v: int) -> int:
    a = v if v >= 0 else -v
    s = 0
    while a:
        a >>= 1
        s += 1
    return s


def neg_ampl(v: int, size: int) -> int:
    # (2^size - 1 + v), v is negative
    return ((1 << size) - 1 + v)


def build_codes_lens(huff_tbl: Dict[int, str]):
    """Convert {sym->'010'} into two lists codes[0..255], lens[0..255]."""
    codes = [0] * 256
    lens = [0] * 256
    for sym, bitstr in huff_tbl.items():
        if bitstr:
            codes[sym] = int(bitstr, 2)
            lens[sym] = len(bitstr)
        else:
            codes[sym] = 0
            lens[sym] = 0
    return codes, lens


def _require_eob_zrl(ac_lens: List[int], name: str):
    if ac_lens[0x00] == 0:
        raise ValueError(f"{name} AC missing EOB (0x00) Huffman code (lens=0)")
    if ac_lens[0xF0] == 0:
        raise ValueError(f"{name} AC missing ZRL (0xF0) Huffman code (lens=0)")


def _check_dc(size: int, diff: int, lens: List[int], blk_idx: int, name: str):
    if size < 0 or size > 15:
        raise ValueError(f"{name} DC category out of range: size={size}, diff={diff}, block={blk_idx}")
    if lens[size] == 0:
        raise ValueError(f"{name} DC missing Huffman code: category={size} (lens=0), diff={diff}, block={blk_idx}")


def _check_ac_sym(sym: int, run: int, size: int, v: int, lens: List[int], blk_idx: int, name: str):
    if sym < 0 or sym > 255:
        raise ValueError(f"{name} AC sym out of range: sym={sym}, run={run}, size={size}, v={v}, block={blk_idx}")
    if run < 0 or run > 15:
        raise ValueError(f"{name} AC run out of range: run={run}, size={size}, v={v}, block={blk_idx}")
    if size < 0 or size > 15:
        raise ValueError(f"{name} AC size out of range: size={size}, v={v}, run={run}, block={blk_idx}")
    if lens[sym] == 0:
        raise ValueError(f"{name} AC missing Huffman code: sym=0x{sym:02X} (lens=0), run={run}, size={size}, v={v}, block={blk_idx}")


def build_scan_bytes_444(
    dpcm_y, rle_y,
    dpcm_cb, rle_cb,
    dpcm_cr, rle_cr,
    huff_tables
) -> bytes:
    """
    Returns already byte-stuffed scan bytes (baseline, interleaved Y Cb Cr, 4:4:4).
    huff_tables:
      {
        "DC_Y": {sym->bitstr}, "AC_Y": {sym->bitstr},
        "DC_CbCr": {sym->bitstr}, "AC_CbCr": {sym->bitstr}
      }
    rle_*: per-block list of (zr, v) tuples
    """
    bw = BitWriter()

    n = len(dpcm_y)

    dc_y_codes, dc_y_lens = build_codes_lens(huff_tables["DC_Y"])
    ac_y_codes, ac_y_lens = build_codes_lens(huff_tables["AC_Y"])
    dc_c_codes, dc_c_lens = build_codes_lens(huff_tables["DC_CbCr"])
    ac_c_codes, ac_c_lens = build_codes_lens(huff_tables["AC_CbCr"])

    _require_eob_zrl(ac_y_lens, "Y")
    _require_eob_zrl(ac_c_lens, "CbCr")

    def _write_ac_block(rle_block, ac_codes, ac_lens, name: str, blk_idx: int) -> None:
        """
        Write one block's AC symbols.

        Note: JPEG blocks do NOT need an explicit EOB if the last non-zero coefficient is at k=63.
        We only force-write EOB if the block ends before k=63 and the provided RLE does not include EOB.
        """
        k = 1  # AC positions 1..63
        saw_eob = False

        for zr, v in rle_block:
            zr = int(zr)
            v = int(v)

            if v == 0:
                sym = (zr << 4)  # size=0 (EOB if zr==0; ZRL if zr==15)
                _check_ac_sym(sym, zr, 0, v, ac_lens, blk_idx, name)
                bw.write_bits(ac_codes[sym], ac_lens[sym])

                if zr == 0:
                    saw_eob = True
                    break

                # ZRL => 16 zeros
                k += 16
            else:
                size = mag_size(v)
                sym = (zr << 4) | size
                _check_ac_sym(sym, zr, size, v, ac_lens, blk_idx, name)
                bw.write_bits(ac_codes[sym], ac_lens[sym])
                bw.write_bits(v if v > 0 else neg_ampl(v, size), size)
                k += zr + 1

            if k > 64:
                raise ValueError(f"{name} AC RLE overflow: k={k} > 64, block={blk_idx}")

        # If no EOB was written and we did not naturally consume all 63 AC positions,
        # we must terminate the block with EOB.
        if (not saw_eob) and (k <= 63):
            _check_ac_sym(0x00, 0, 0, 0, ac_lens, blk_idx, name)
            bw.write_bits(ac_codes[0x00], ac_lens[0x00])

    for i in range(n):
        # ---- Y DC ----
        diff = int(dpcm_y[i])
        size = mag_size(diff)
        _check_dc(size, diff, dc_y_lens, i, "Y")
        bw.write_bits(dc_y_codes[size], dc_y_lens[size])
        if size:
            bw.write_bits(diff if diff > 0 else neg_ampl(diff, size), size)

        # ---- Y AC ----
        _write_ac_block(rle_y[i], ac_y_codes, ac_y_lens, "Y", i)

        # ---- Cb DC ----
        diff = int(dpcm_cb[i])
        size = mag_size(diff)
        _check_dc(size, diff, dc_c_lens, i, "CbCr")
        bw.write_bits(dc_c_codes[size], dc_c_lens[size])
        if size:
            bw.write_bits(diff if diff > 0 else neg_ampl(diff, size), size)

        # ---- Cb AC ----
        _write_ac_block(rle_cb[i], ac_c_codes, ac_c_lens, "CbCr", i)

        # ---- Cr DC ----
        diff = int(dpcm_cr[i])
        size = mag_size(diff)
        _check_dc(size, diff, dc_c_lens, i, "CbCr")
        bw.write_bits(dc_c_codes[size], dc_c_lens[size])
        if size:
            bw.write_bits(diff if diff > 0 else neg_ampl(diff, size), size)

        # ---- Cr AC ----
        _write_ac_block(rle_cr[i], ac_c_codes, ac_c_lens, "CbCr", i)

    bw.flush_one()
    return bw.get_bytes()
