"""
Canonical Huffman utilities for JPEG.

JPEG decoders reconstruct Huffman codes canonically from:
  - Li: number of codes for each length (1..16)
  - HUFFVAL: symbols listed in canonical order (usually by length, then symbol)

If encoder writes scan bits using a non-canonical code assignment (even if prefix-free),
standard decoders will decode incorrectly.

This module converts any {symbol -> bitstring} table into its canonical equivalent
while keeping the same code lengths.
"""
from __future__ import annotations

from typing import Dict, List


def canonicalize_huffman_table(tbl: Dict[int, str]) -> Dict[int, str]:
    """
    Convert a Huffman table {symbol -> bitstring} into canonical form,
    preserving each symbol's code length.

    Canonical ordering used here: (length, symbol).
    This matches typical JPEG encoders/decoders and is safe for interoperability.

    Returns:
        Dict[int, str]: canonical {symbol -> bitstring}
    """
    if not isinstance(tbl, dict) or not tbl:
        raise ValueError("Huffman table must be a non-empty dict")

    # 1) extract code lengths
    sym_len: Dict[int, int] = {}
    for sym, bits in tbl.items():
        if not isinstance(sym, int):
            raise TypeError(f"Symbol must be int, got {type(sym)}")
        if sym < 0 or sym > 255:
            raise ValueError(f"Symbol out of range 0..255: {sym}")
        if not isinstance(bits, str) or any(c not in "01" for c in bits):
            raise ValueError(f"Bits must be '0'/'1' string for sym={sym}, got {bits!r}")
        L = len(bits)
        if L < 1 or L > 16:
            raise ValueError(f"Code length must be 1..16 for sym={sym}, got {L}")
        sym_len[sym] = L

    # 2) group symbols by length, sort symbols within each length
    by_len: List[List[int]] = [[] for _ in range(17)]  # index 1..16
    for sym, L in sym_len.items():
        by_len[L].append(sym)
    for L in range(1, 17):
        by_len[L].sort()

    # 3) assign canonical codes
    canon: Dict[int, str] = {}
    code = 0
    for L in range(1, 17):
        code <<= 1
        for sym in by_len[L]:
            canon[sym] = format(code, f"0{L}b")
            code += 1

    return canon


def canonicalize_huffman_tables(huff_tables: Dict[str, Dict[int, str]]) -> Dict[str, Dict[int, str]]:
    """
    Canonicalize a full set of JPEG tables:
      keys: DC_Y, AC_Y, DC_CbCr, AC_CbCr

    Returns a new dict (does not mutate input).
    """
    if not isinstance(huff_tables, dict) or not huff_tables:
        raise ValueError("huff_tables must be a non-empty dict")

    out: Dict[str, Dict[int, str]] = {}
    for k, v in huff_tables.items():
        out[k] = canonicalize_huffman_table(v)
    return out