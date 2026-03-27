"""
Author: Huy Hiep Nguyen
Copyright (c) 2026 Huy Hiep Nguyen
"""
from __future__ import annotations

from typing import List, Tuple, Dict, Optional, Union
from bitstring import BitArray

from util import huffman_tables as fixed_ht


# ---------------------------
# JPEG entropy bit reader
# ---------------------------
class JPEGBitReader:
    """
    Read bits MSB-first from entropy-coded segment bytes.
    Handles:
      - byte stuffing: 0xFF 0x00 => data byte 0xFF
      - restart markers: 0xFF D0..D7 (skip, and align to byte boundary)
    """
    __slots__ = ("data", "i", "cur", "nbits", "ended")

    def __init__(self, data: bytes):
        self.data = data
        self.i = 0          # byte index
        self.cur = 0        # current byte buffer
        self.nbits = 0      # bits remaining in cur
        self.ended = False

    def _read_next_data_byte(self) -> int:
        """Return next data byte, consuming stuffing / skipping RST markers."""
        if self.ended:
            raise EOFError("Entropy stream ended")

        n = len(self.data)
        while self.i < n:
            b = self.data[self.i]
            self.i += 1

            if b != 0xFF:
                return b

            # b == 0xFF, need lookahead
            if self.i >= n:
                # truncated
                self.ended = True
                raise EOFError("Truncated after 0xFF")

            nxt = self.data[self.i]
            self.i += 1

            if nxt == 0x00:
                # stuffed 0xFF data byte
                return 0xFF

            # Restart marker (RST0..RST7)
            if 0xD0 <= nxt <= 0xD7:
                # Align to next byte boundary: drop any buffered bits
                self.cur = 0
                self.nbits = 0
                # Continue reading next real data byte
                continue

            # Other markers should not appear inside entropy data for baseline scans.
            # Treat as end of entropy segment.
            self.ended = True
            raise EOFError("Entropy stream ended (marker encountered)")

        self.ended = True
        raise EOFError("Entropy stream ended")

    def read_bit(self) -> int:
        """Read 1 bit (0/1), MSB-first."""
        if self.nbits == 0:
            self.cur = self._read_next_data_byte()
            self.nbits = 8
        self.nbits -= 1
        return (self.cur >> self.nbits) & 1

    def read_bits(self, n: int) -> int:
        """Read n bits, MSB-first, return as int."""
        v = 0
        for _ in range(n):
            v = (v << 1) | self.read_bit()
        return v

    def read_bits_as_str(self, n: int) -> str:
        """Read n bits as '0'/'1' string (debug-friendly)."""
        out = []
        for _ in range(n):
            out.append("1" if self.read_bit() else "0")
        return "".join(out)


# ---------------------------
# Huffman helpers
# ---------------------------
def _build_reverse_table(huff_tbl: Dict[int, str]) -> Dict[str, int]:
    # huff_tbl: {symbol -> bitstring}
    # reverse: {bitstring -> symbol}
    return {v: k for k, v in huff_tbl.items()}


def _receive_extend(v: int, size: int) -> int:
    """
    JPEG RECEIVE+EXTEND:
    If MSB of v is 0, then v is negative:
      v = v - (1<<size) + 1
    """
    if size == 0:
        return 0
    if v < (1 << (size - 1)):
        v = v - (1 << size) + 1
    return v


def _decode_huff_symbol(reader: JPEGBitReader, rev: Dict[str, int], max_len: int = 16) -> Tuple[int, str]:
    """
    Decode one Huffman symbol using reverse table (bitstring->symbol).
    Returns (symbol, code_bits_str).
    """
    code = ""
    for _ in range(max_len):
        bit = reader.read_bit()
        code += "1" if bit else "0"
        sym = rev.get(code)
        if sym is not None:
            return sym, code
    raise ValueError("Huffman code not found within max_len")


def _decode_dc(reader: JPEGBitReader, dc_rev: Dict[str, int]) -> Tuple[int, BitArray]:
    """
    Decode one DC coefficient diff value.
    Returns (diff_value, encoded_bits(BitArray)).
    Encoded bits include: Huffman code bits + amplitude bits.
    """
    size, code_bits = _decode_huff_symbol(reader, dc_rev)
    bits_str = code_bits
    if size == 0:
        return 0, BitArray(bin=bits_str)

    amp = reader.read_bits(size)
    amp_bits = format(amp, f"0{size}b")
    bits_str += amp_bits

    diff = _receive_extend(amp, size)
    return diff, BitArray(bin=bits_str)


def _decode_ac(reader: JPEGBitReader, ac_rev: Dict[str, int]) -> Tuple[Tuple[int, int], BitArray]:
    """
    Decode one AC RLE tuple (run, value) or (0,0)=EOB or (15,0)=ZRL.
    Returns ((run,value), encoded_bits(BitArray)).
    """
    rs, code_bits = _decode_huff_symbol(reader, ac_rev)
    run = (rs >> 4) & 0xF
    size = rs & 0xF

    bits_str = code_bits

    if rs == 0x00:  # EOB
        return (0, 0), BitArray(bin=bits_str)

    if rs == 0xF0:  # ZRL
        return (15, 0), BitArray(bin=bits_str)

    # size == 0 but not ZRL/EOB is invalid
    if size == 0:
        raise ValueError(f"Invalid AC symbol rs=0x{rs:02X} (size=0 but not EOB/ZRL)")

    amp = reader.read_bits(size)
    amp_bits = format(amp, f"0{size}b")
    bits_str += amp_bits

    val = _receive_extend(amp, size)
    return (run, val), BitArray(bin=bits_str)


# ---------------------------
# Public API (keep signatures compatible)
# ---------------------------
def deinterleave(
    huffman_bitstream: Union[BitArray, bytes],
    num_mcus: int,
    huff_tables: Optional[Dict] = None
):
    """
    Split entropy-coded stream into per-block DC bitarrays and AC bitarrays
    in 4:4:4 interleaving order: Y, Cb, Cr for each MCU (block).
    NOTE: This implementation is JPEG-standard (handles FF00, RST).
    """
    # Accept BitArray or bytes
    if isinstance(huffman_bitstream, BitArray):
        # BitArray -> bytes (must be byte-aligned)
        data = huffman_bitstream.tobytes()
    else:
        data = bytes(huffman_bitstream)

    reader = JPEGBitReader(data)

    if huff_tables is None:
        dc_y_rev = _build_reverse_table(fixed_ht.DC_Y)
        ac_y_rev = _build_reverse_table(fixed_ht.AC_Y)
        dc_c_rev = _build_reverse_table(fixed_ht.DC_CbCr)
        ac_c_rev = _build_reverse_table(fixed_ht.AC_CbCr)
    else:
        dc_y_rev = _build_reverse_table(huff_tables["DC_Y"])
        ac_y_rev = _build_reverse_table(huff_tables["AC_Y"])
        dc_c_rev = _build_reverse_table(huff_tables["DC_CbCr"])
        ac_c_rev = _build_reverse_table(huff_tables["AC_CbCr"])

    encoded_dc_y: List[BitArray] = []
    encoded_dc_cb: List[BitArray] = []
    encoded_dc_cr: List[BitArray] = []
    encoded_ac_y: List[BitArray] = []
    encoded_ac_cb: List[BitArray] = []
    encoded_ac_cr: List[BitArray] = []

    def _read_ac_bits_for_block(ac_rev: Dict[str, int]) -> BitArray:
        """
        Read AC entropy for ONE 8x8 block.
        IMPORTANT: A block does NOT necessarily end with an explicit EOB (0x00) symbol
        if the last non-zero coefficient is at k=63. Stop when either:
          - EOB is seen, or
          - k runs past 63 (i.e. all 63 AC positions are consumed).
        """
        ac_bits = BitArray()
        k = 1  # AC positions 1..63
        while k <= 63:
            (run, val), bits = _decode_ac(reader, ac_rev)
            ac_bits += bits

            if (run, val) == (0, 0):  # EOB
                break
            if (run, val) == (15, 0):  # ZRL => 16 zeros
                k += 16
                continue

            # normal (RUN,SIZE): RUN zeros then one non-zero coefficient
            k += run + 1
        return ac_bits

    # Decode MCU blocks in order: Y, Cb, Cr
    for mcu_i in range(num_mcus):
        try:
            # Y DC
            _, dc_bits = _decode_dc(reader, dc_y_rev)
            encoded_dc_y.append(dc_bits)

            # Y AC
            encoded_ac_y.append(_read_ac_bits_for_block(ac_y_rev))

            # Cb DC
            _, dc_bits = _decode_dc(reader, dc_c_rev)
            encoded_dc_cb.append(dc_bits)

            # Cb AC
            encoded_ac_cb.append(_read_ac_bits_for_block(ac_c_rev))

            # Cr DC
            _, dc_bits = _decode_dc(reader, dc_c_rev)
            encoded_dc_cr.append(dc_bits)

            # Cr AC
            encoded_ac_cr.append(_read_ac_bits_for_block(ac_c_rev))

        except EOFError as e:
            raise EOFError(f"Entropy ended early at MCU {mcu_i}/{num_mcus}: {e}")

    return encoded_dc_y, encoded_dc_cb, encoded_dc_cr, encoded_ac_y, encoded_ac_cb, encoded_ac_cr


def decode_dc_value(bitstream: BitArray, huffman_table: Dict[int, str], pos: int):
    """
    Kept for compatibility. Decodes from BitArray starting at bit pos.
    NOTE: This legacy function does NOT handle FF00 markers because BitArray has no byte context.
    Prefer using deinterleave() which is JPEG-standard.
    """
    rev = _build_reverse_table(huffman_table)
    code = ""
    i = pos
    while i < len(bitstream):
        code += "1" if bitstream[i] else "0"
        sym = rev.get(code)
        if sym is not None:
            size = sym
            if size == 0:
                return 0, i + 1
            amp_bits = bitstream[i+1:i+1+size]
            amp = int(amp_bits.bin, 2)
            val = _receive_extend(amp, size)
            return val, i + 1 + size
        i += 1
    raise ValueError(f"Could not decode DC value starting at position {pos}")


def decode_ac_tuple(bitstream: BitArray, huffman_table: Dict[int, str], pos: int):
    """
    Kept for compatibility (legacy).
    """
    rev = _build_reverse_table(huffman_table)
    code = ""
    i = pos
    while i < len(bitstream):
        code += "1" if bitstream[i] else "0"
        rs = rev.get(code)
        if rs is not None:
            if rs == 0x00:
                return (0, 0), i + 1
            run = (rs >> 4) & 0xF
            size = rs & 0xF
            if rs == 0xF0:
                return (15, 0), i + 1
            if size == 0:
                raise ValueError(f"Invalid AC coefficient: run={run}, size=0")
            amp_bits = bitstream[i+1:i+1+size]
            amp = int(amp_bits.bin, 2)
            val = _receive_extend(amp, size)
            return (run, val), i + 1 + size
        i += 1
    raise ValueError(f"Could not decode AC tuple starting at position {pos}")


def huffman_decode_dc(encoded_dc_list: List[BitArray], huffman_table: Dict[int, str]) -> List[int]:
    dpcm_values = []
    for encoded_dc in encoded_dc_list:
        dc_value, _ = decode_dc_value(encoded_dc, huffman_table, 0)
        dpcm_values.append(dc_value)
    return dpcm_values


def huffman_decode_ac(encoded_ac_list: List[BitArray], huffman_table: Dict[int, str]) -> List[List[Tuple[int, int]]]:
    rle_list = []
    for encoded_ac in encoded_ac_list:
        ac_tuples = []
        pos = 0
        while pos < len(encoded_ac):
            tup, pos = decode_ac_tuple(encoded_ac, huffman_table, pos)
            ac_tuples.append(tup)
            if tup == (0, 0):
                break
        rle_list.append(ac_tuples)
    return rle_list
