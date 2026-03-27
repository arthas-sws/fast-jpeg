# encoder/huffman_stats.py
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple


def bits_required(v: int) -> int:
    """JPEG category for amplitude (abs). 0 -> 0, else floor(log2(abs(v)))+1"""
    if v == 0:
        return 0
    a = abs(int(v))
    return a.bit_length()


@dataclass
class HuffmanSymbolStats:
    # DC categories: {cat -> count}
    dc_y: Counter
    dc_c: Counter  # CbCr merged
    # AC run-size symbols packed as rs=(run<<4)|size : {rs -> count}
    ac_y: Counter
    ac_c: Counter  # CbCr merged


def _accumulate_dc(dc_diffs: Iterable[int]) -> Counter:
    c = Counter()
    for d in dc_diffs:
        c[bits_required(int(d))] += 1
    return c


def _accumulate_ac_from_rle_blocks(rle_blocks: Iterable[Any]) -> Counter:
    """
    Robustly accumulate AC symbols from many possible RLE representations.

    We try to support common patterns:
    - per-block list of tuples: (run, value) where value!=0 except EOB
    - per-block list of tuples: (run, size, amp_bits/amp_value/whatever)
    - per-block list of ints: rs where rs=(run<<4)|size
    - list already flattened: same as above but not nested (we detect)

    We count *symbols only*:
      - normal: rs=(run<<4)|size
      - EOB: rs=0x00
      - ZRL: rs=0xF0
    """
    c = Counter()

    def add_rs(run: int, size: int):
        rs = ((int(run) & 0xF) << 4) | (int(size) & 0xF)
        c[rs] += 1

    def handle_token(tok: Any):
        # case: packed rs integer
        if isinstance(tok, int):
            rs = tok
            # accept 0..255
            if 0 <= rs <= 255:
                c[rs] += 1
                return
            # if it's actually amplitude, ignore
            return

        if isinstance(tok, tuple) or isinstance(tok, list):
            if len(tok) == 0:
                return
            if len(tok) == 1 and isinstance(tok[0], int):
                handle_token(tok[0])
                return

            # (run, value)
            if len(tok) == 2 and isinstance(tok[0], int):
                run = int(tok[0])
                v = tok[1]
                # EOB is often represented as (0,0)
                if isinstance(v, int):
                    size = bits_required(v)
                    add_rs(run, size)
                    return
                # if second isn't int, can't infer size; ignore
                return

            # (run, size, xxx...)
            if len(tok) >= 2 and isinstance(tok[0], int) and isinstance(tok[1], int):
                run = int(tok[0])
                size = int(tok[1])
                add_rs(run, size)
                return

        # unknown token: ignore
        return

    # Detect nested vs flat
    # If first element is list/tuple and looks like block tokens, treat as nested
    rle_blocks = list(rle_blocks)
    if len(rle_blocks) == 0:
        return c

    first = rle_blocks[0]
    if isinstance(first, (list, tuple)) and (len(first) == 0 or isinstance(first[0], (list, tuple, int))):
        # nested blocks: iterate each block
        for blk in rle_blocks:
            if isinstance(blk, (list, tuple)):
                for tok in blk:
                    handle_token(tok)
            else:
                handle_token(blk)
    else:
        # flat stream
        for tok in rle_blocks:
            handle_token(tok)

    return c


def collect_stats(
    dc_diffs_y: Iterable[int],
    dc_diffs_cb: Iterable[int],
    dc_diffs_cr: Iterable[int],
    rle_y: Iterable[Any],
    rle_cb: Iterable[Any],
    rle_cr: Iterable[Any],
) -> HuffmanSymbolStats:
    dc_y = _accumulate_dc(dc_diffs_y)
    # merge CbCr for statistics like baseline JPEG commonly does
    dc_c = _accumulate_dc(list(dc_diffs_cb) + list(dc_diffs_cr))

    ac_y = _accumulate_ac_from_rle_blocks(rle_y)
    ac_c = _accumulate_ac_from_rle_blocks(list(rle_cb) + list(rle_cr))

    return HuffmanSymbolStats(dc_y=dc_y, dc_c=dc_c, ac_y=ac_y, ac_c=ac_c)


def _topk(counter: Counter, k: int = 10):
    return counter.most_common(k)


def print_stats(stats: HuffmanSymbolStats, k: int = 10, prefix: str = "") -> None:
    def fmt_rs(rs: int) -> str:
        run = (rs >> 4) & 0xF
        size = rs & 0xF
        if rs == 0x00:
            return "EOB(0x00)"
        if rs == 0xF0:
            return "ZRL(0xF0)"
        return f"({run},{size})=0x{rs:02X}"

    print(f"{prefix}DC_Y top-{k}: {_topk(stats.dc_y, k)}")
    print(f"{prefix}DC_CbCr top-{k}: {_topk(stats.dc_c, k)}")

    acy = [(fmt_rs(rs), cnt) for rs, cnt in _topk(stats.ac_y, k)]
    acc = [(fmt_rs(rs), cnt) for rs, cnt in _topk(stats.ac_c, k)]
    print(f"{prefix}AC_Y top-{k}: {acy}")
    print(f"{prefix}AC_CbCr top-{k}: {acc}")