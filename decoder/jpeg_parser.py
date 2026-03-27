"""
Author: Huy Hiep Nguyen
Copyright (c) 2026 Huy Hiep Nguyen

JPEG parser:
- Parse DQT tables
- Parse DHT tables (optional)
- Extract entropy-coded scan bytes AFTER SOS, stopping at next real marker
  while handling FF00 stuffing and RST markers.

IMPORTANT:
This parser returns huffman_bitstream as BYTES (entropy-coded scan bytes),
NOT BitArray. The Huffman decoder should use a JPEG-standard bit reader
to handle stuffing/markers properly.
"""
import os
from typing import Tuple, Dict, Optional

import numpy as np

from util import logger
from util import huffman_tables as fixed_ht
from decoder.dezigzag import dezigzag

DEBUG = os.environ.get("FASTJPEG_DEBUG", "0") == "1"


def _read_bits(data: bytes, bitpos: int, nbits: int) -> tuple[int, int]:
    v = 0
    total = len(data) * 8
    if bitpos + nbits > total:
        raise ValueError("APP15 v3 bitstream truncated")
    for _ in range(nbits):
        bi = bitpos >> 3
        bj = 7 - (bitpos & 7)
        v = (v << 1) | ((data[bi] >> bj) & 1)
        bitpos += 1
    return v, bitpos


def _read_ue_golomb(data: bytes, bitpos: int) -> tuple[int, int]:
    total = len(data) * 8
    zeros = 0
    while True:
        if bitpos >= total:
            raise ValueError("APP15 v3 Exp-Golomb truncated")
        bit, bitpos = _read_bits(data, bitpos, 1)
        if bit == 1:
            break
        zeros += 1
    if zeros == 0:
        return 0, bitpos
    suffix, bitpos = _read_bits(data, bitpos, zeros)
    code_num = (1 << zeros) + suffix
    return code_num - 1, bitpos


def _unpack_mode_map_rle_ue(data: bytes, hb: int, wb: int) -> np.ndarray:
    mm = np.empty((hb, wb), dtype=np.uint8)
    bitpos = 0
    for r in range(hb):
        c = 0
        while c < wb:
            mode, bitpos = _read_bits(data, bitpos, 2)
            run_m1, bitpos = _read_ue_golomb(data, bitpos)
            run = int(run_m1) + 1
            end = min(wb, c + run)
            mm[r, c:end] = np.uint8(mode & 0x03)
            c = end
    return mm


def _unpack_mode_map_sparse_non3(data: bytes, hb: int, wb: int) -> np.ndarray:
    mm = np.full((hb, wb), 3, dtype=np.uint8)
    bitpos = 0
    for r in range(hb):
        k_non3, bitpos = _read_ue_golomb(data, bitpos)
        prev = -1
        for _ in range(int(k_non3)):
            delta, bitpos = _read_ue_golomb(data, bitpos)
            col = prev + 1 + int(delta)
            if col < 0 or col >= wb:
                raise ValueError("APP15 v4 sparse decode column out of range")
            mode, bitpos = _read_bits(data, bitpos, 2)
            mm[r, col] = np.uint8(mode & 0x03)
            prev = col
    return mm


def _unpack_keep_map_binary_runs(data: bytes, hb: int, wb: int) -> np.ndarray:
    mm = np.zeros((hb, wb), dtype=np.uint8)
    bitpos = 0
    for r in range(hb):
        if wb <= 0:
            continue
        cur, bitpos = _read_bits(data, bitpos, 1)
        c = 0
        while c < wb:
            run_m1, bitpos = _read_ue_golomb(data, bitpos)
            run = int(run_m1) + 1
            end = min(wb, c + run)
            mm[r, c:end] = np.uint8(1 if int(cur) != 0 else 0)
            c = end
            cur = 1 - int(cur)
    return mm


def _canonical_code_map_from_dht(bits_16: bytes, symbols: bytes) -> Dict[int, str]:
    """
    JPEG canonical Huffman reconstruction.
    bits_16: 16 bytes, number of codes of length 1..16
    symbols: concatenated symbols in canonical order (by increasing code)
    returns: {symbol:int -> bitstring:str}
    """
    counts = list(bits_16)
    code_map: Dict[int, str] = {}
    code = 0
    k = 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            sym = symbols[k]
            code_map[int(sym)] = format(code, f"0{length}b")
            code += 1
            k += 1
        code <<= 1
    return code_map


def _read_u16be(b: bytes, pos: int) -> int:
    return (b[pos] << 8) | b[pos + 1]


def extract_entropy_scan_bytes(jpeg_bytes: bytes, scan_start: int) -> tuple[bytes, int]:
    """
    Extract entropy-coded scan bytes starting at scan_start (right after SOS payload),
    stopping at the next real marker (not stuffing, not RST).

    KEEP bytes as-is:
      - FF 00 : keep both bytes (stuffing)
      - FF D0..D7 : keep both bytes (RST markers)
      - FF xx (others) : real marker => end scan BEFORE this FF
    """
    out = bytearray()
    i = scan_start
    n = len(jpeg_bytes)

    while i < n:
        b = jpeg_bytes[i]
        if b != 0xFF:
            out.append(b)
            i += 1
            continue

        # b == 0xFF
        if i + 1 >= n:
            return bytes(out), n

        nxt = jpeg_bytes[i + 1]

        if nxt == 0x00:
            # stuffed FF data byte, KEEP both
            out.append(0xFF)
            out.append(0x00)
            i += 2
            continue

        if 0xD0 <= nxt <= 0xD7:
            # restart marker, KEEP both (bitreader will skip)
            out.append(0xFF)
            out.append(nxt)
            i += 2
            continue

        # otherwise: real marker => stop before this 0xFF
        return bytes(out), i

    return bytes(out), n



def _try_parse_app15_mode_map_chunk(payload: bytes) -> Optional[dict]:
    """
    Parse one FastJPEG mode_map APP15 segment payload.

    Format (magic in b"FJMD" transform / b"FJPD" predictor modes / b"FJPO" predictor override):
      version=1:
        magic(4) version(u8) block_size(u8) Hb(u16) Wb(u16) ratio(f32) flat(f32) modes(u8 * Hb*Wb)
      version=2:
        magic(4) version(u8) block_size(u8) Hb(u16) Wb(u16) ratio(f32) flat(f32) chunk_index(u16) chunk_count(u16) data(bytes)
        where data encodes packed 2-bit modes (4 blocks per byte), split across chunk_count APP15 segments.
    """
    import struct

    if payload is None or len(payload) < 18:
        return None
    magic = payload[0:4]
    if magic not in (b"FJMD", b"FJPD", b"FJPO"):
        return None

    version = int(payload[4])
    block_size = int(payload[5])
    if block_size != 8:
        return None

    hb, wb = struct.unpack_from(">HH", payload, 6)
    hb = int(hb)
    wb = int(wb)
    if hb <= 0 or wb <= 0:
        return None

    ratio, flat = struct.unpack_from(">ff", payload, 10)

    if version == 1:
        header_len = 4 + 1 + 1 + 2 + 2 + 4 + 4
        need = header_len + (hb * wb)
        if len(payload) < need:
            return None
        data = payload[header_len:need]
        return {
            "magic": bytes(magic),
            "version": 1,
            "block_size": 8,
            "hb": hb,
            "wb": wb,
            "ratio": float(ratio),
            "flat": float(flat),
            "chunk_index": 0,
            "chunk_count": 1,
            "data": data,
        }

    if version in (2, 3, 4, 5):
        header_len = 4 + 1 + 1 + 2 + 2 + 4 + 4 + 2 + 2
        if len(payload) < header_len:
            return None
        chunk_index, chunk_count = struct.unpack_from(">HH", payload, 18)
        chunk_index = int(chunk_index)
        chunk_count = int(chunk_count)
        if chunk_count <= 0 or chunk_index < 0 or chunk_index >= chunk_count:
            return None
        data = payload[header_len:]
        return {
            "magic": bytes(magic),
            "version": int(version),
            "block_size": 8,
            "hb": hb,
            "wb": wb,
            "ratio": float(ratio),
            "flat": float(flat),
            "chunk_index": chunk_index,
            "chunk_count": chunk_count,
            "data": data,
        }

    return None


def parse_jpeg_bitstream(
    jpeg_bitstream: bytes
) -> Tuple[bytes, np.ndarray, np.ndarray, Dict, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Returns:
            huffman_bitstream_bytes, quant_lum(1,8,8), quant_chrom(1,8,8), huff_tables(dict),
            mode_map(optional), predict_mode_map(optional), predict_override_map(optional)
    """
    pos = 0
    quant_lum: Optional[np.ndarray] = None
    quant_chrom: Optional[np.ndarray] = None

    # Parsed Huffman tables from DHT: (tc, th) -> {symbol->bits}
    # tc: 0=DC,1=AC ; th: table id (0=Y,1=CbCr)
    dht_tables: Dict[tuple, Dict[int, str]] = {}

    if jpeg_bitstream is None or len(jpeg_bitstream) < 4:
        raise ValueError("Invalid JPEG: empty/too short")
    if jpeg_bitstream[pos:pos + 2] != bytes.fromhex("FF D8"):
        raise ValueError("Invalid JPEG: Missing SOI marker")
    pos += 2

    scan_bytes: Optional[bytes] = None
    mode_map: Optional[np.ndarray] = None
    predict_mode_map: Optional[np.ndarray] = None
    predict_override_map: Optional[np.ndarray] = None

    app15_info_by_magic: dict[bytes, dict] = {}
    app15_chunks_by_magic: dict[bytes, dict[int, bytes]] = {}

    # Parse markers sequentially
    while pos < len(jpeg_bitstream) - 1:
        if jpeg_bitstream[pos] != 0xFF:
            raise ValueError(f"Expected marker at position {pos}")
        # skip fill 0xFFs
        while pos < len(jpeg_bitstream) and jpeg_bitstream[pos] == 0xFF:
            pos += 1
        if pos >= len(jpeg_bitstream):
            break

        marker = jpeg_bitstream[pos]
        pos += 1

        # EOI
        if marker == 0xD9:
            break

        # Standalone markers (no length)
        if marker in (0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0x01):
            continue

        # Need length
        if pos + 2 > len(jpeg_bitstream):
            raise ValueError("Truncated JPEG while reading segment length")
        seg_len = _read_u16be(jpeg_bitstream, pos)
        pos += 2
        seg_payload_start = pos
        seg_payload_end = pos + (seg_len - 2)
        if seg_payload_end > len(jpeg_bitstream):
            raise ValueError("Truncated JPEG segment payload")

        # DQT
        if marker == 0xDB:
            # Can contain multiple tables; parse all within segment
            p = seg_payload_start
            while p < seg_payload_end:
                table_info = jpeg_bitstream[p]
                p += 1
                precision = (table_info >> 4) & 0x0F
                table_id = table_info & 0x0F
                if precision != 0:
                    raise ValueError("Only 8-bit DQT supported in this project")
                if p + 64 > seg_payload_end:
                    raise ValueError("Truncated DQT table data")
                table_data = jpeg_bitstream[p:p + 64]
                p += 64

                table_array = np.frombuffer(table_data, dtype=np.uint8).astype(np.int32)
                table_8x8 = dezigzag(np.expand_dims(table_array, axis=0))
                if table_id == 0:
                    quant_lum = table_8x8
                elif table_id == 1:
                    quant_chrom = table_8x8
            pos = seg_payload_end
            continue

        # APPn (APP0..APP15): look for APP15 mode_map payload
        if 0xE0 <= marker <= 0xEF:
            if marker == 0xEF:
                payload = jpeg_bitstream[seg_payload_start:seg_payload_end]
                info = _try_parse_app15_mode_map_chunk(payload)
                if info is not None:
                    target_magic = bytes(info["magic"])
                    if info["version"] == 1:
                        mm = np.frombuffer(info["data"], dtype=np.uint8).reshape(info["hb"], info["wb"])
                        if target_magic == b"FJMD":
                            mode_map = mm
                        elif target_magic == b"FJPD":
                            predict_mode_map = mm
                        elif target_magic == b"FJPO":
                            predict_override_map = mm
                    else:
                        if target_magic not in app15_info_by_magic:
                            app15_info_by_magic[target_magic] = info
                        else:
                            # must match initial header
                            for k in ["version", "block_size", "hb", "wb"]:
                                if int(info[k]) != int(app15_info_by_magic[target_magic][k]):
                                    info = None
                                    break
                        if info is not None:
                            if target_magic not in app15_chunks_by_magic:
                                app15_chunks_by_magic[target_magic] = {}
                            app15_chunks_by_magic[target_magic][int(info["chunk_index"])] = bytes(info["data"])
                            if len(app15_chunks_by_magic[target_magic]) == int(app15_info_by_magic[target_magic]["chunk_count"]):
                                # reconstruct packed mode map
                                hb = int(app15_info_by_magic[target_magic]["hb"])
                                wb = int(app15_info_by_magic[target_magic]["wb"])
                                n_blocks = hb * wb
                                packed = b"".join(
                                    app15_chunks_by_magic[target_magic][i]
                                    for i in range(int(app15_info_by_magic[target_magic]["chunk_count"]))
                                )
                                version = int(app15_info_by_magic[target_magic]["version"])
                                if version == 2:
                                    need_bytes = (n_blocks + 3) // 4
                                    if len(packed) < need_bytes:
                                        # incomplete
                                        pass
                                    else:
                                        packed = packed[:need_bytes]
                                        arr = np.frombuffer(packed, dtype=np.uint8)
                                        modes = np.empty(arr.size * 4, dtype=np.uint8)
                                        modes[0::4] = arr & 0x03
                                        modes[1::4] = (arr >> 2) & 0x03
                                        modes[2::4] = (arr >> 4) & 0x03
                                        modes[3::4] = (arr >> 6) & 0x03
                                        mm = modes[:n_blocks].reshape(hb, wb)
                                        if target_magic == b"FJMD":
                                            mode_map = mm
                                        elif target_magic == b"FJPD":
                                            predict_mode_map = mm
                                        elif target_magic == b"FJPO":
                                            predict_override_map = mm
                                else:
                                    if version == 3:
                                        mm = _unpack_mode_map_rle_ue(packed, hb, wb)
                                    elif version == 4:
                                        mm = _unpack_mode_map_sparse_non3(packed, hb, wb)
                                    else:
                                        mm = _unpack_keep_map_binary_runs(packed, hb, wb)
                                    if target_magic == b"FJMD":
                                        mode_map = mm
                                    elif target_magic == b"FJPD":
                                        predict_mode_map = mm
                                    elif target_magic == b"FJPO":
                                        predict_override_map = mm
            pos = seg_payload_end
            continue

        # DHT
        if marker == 0xC4:
            p = seg_payload_start
            while p < seg_payload_end:
                ht_info = jpeg_bitstream[p]
                p += 1
                tc = (ht_info >> 4) & 0x0F
                th = ht_info & 0x0F
                bits_16 = jpeg_bitstream[p:p + 16]
                p += 16
                num_syms = sum(bits_16)
                syms = jpeg_bitstream[p:p + num_syms]
                p += num_syms
                dht_tables[(tc, th)] = _canonical_code_map_from_dht(bits_16, syms)
            pos = seg_payload_end
            continue

        # SOS: start of scan
        if marker == 0xDA:
            # After SOS payload ends, entropy-coded data begins
            scan_start = seg_payload_end
            scan_bytes, marker_pos = extract_entropy_scan_bytes(jpeg_bitstream, scan_start)
            if DEBUG:
                logger.info(f"SOS at {seg_payload_start-4}, scan_start={scan_start}, scan_len={len(scan_bytes)}, next_marker_pos={marker_pos}")
            pos = marker_pos  # continue parsing from marker (should be EOI normally)
            # Baseline JPEG usually ends scan then EOI; we stop after first scan
            break

        # Other segments: just skip payload
        pos = seg_payload_end

    if scan_bytes is None:
        raise ValueError("No entropy-coded scan data found (missing SOS?)")
    if quant_lum is None or quant_chrom is None:
        raise ValueError("Missing quantization tables (DQT)")

    # Map parsed tables to project naming.
    if (0, 0) in dht_tables and (1, 0) in dht_tables and (0, 1) in dht_tables and (1, 1) in dht_tables:
        huff_tables = {
            "DC_Y": dht_tables[(0, 0)],
            "AC_Y": dht_tables[(1, 0)],
            "DC_CbCr": dht_tables[(0, 1)],
            "AC_CbCr": dht_tables[(1, 1)],
        }
        if DEBUG:
            logger.info("Parsed Huffman tables from DHT.")
    else:
        huff_tables = {
            "DC_Y": fixed_ht.DC_Y,
            "AC_Y": fixed_ht.AC_Y,
            "DC_CbCr": fixed_ht.DC_CbCr,
            "AC_CbCr": fixed_ht.AC_CbCr,
        }
        if DEBUG:
            logger.info("No complete DHT found; fallback to fixed Huffman tables.")

    # NOTE: keep backward compatibility via tuple length handling in decoder.decode
    # (older code expects 3 or 4 items).
    return scan_bytes, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map, predict_override_map
