"""
Author: Huy Hiep Nguyen
Copyright (c) 2026 Huy Hiep Nguyen

JPEG bitstream builder module.

References:
- https://en.wikipedia.org/wiki/JPEG_File_Interchange_Format
- https://yasoob.me/posts/understanding-and-writing-jpeg-decoder-in-python/
"""
import sys
from typing import Dict
import numpy as np
from bitstring import BitArray

from .zigzag import zigzag


def _ue_golomb_bits(v: int) -> str:
    """Unsigned Exp-Golomb code for non-negative integer v."""
    if v < 0:
        raise ValueError("Exp-Golomb expects non-negative value")
    code_num = int(v) + 1
    b = format(code_num, "b")
    return ("0" * (len(b) - 1)) + b


def _pack_mode_map_rle_ue(mm: np.ndarray) -> bytes:
    """
    Pack 2D mode_map using row-wise RLE tokens.
    Token format:
      mode:2 bits (0..3)
      run_minus1: ue(v) Exp-Golomb
    Decoder reconstructs rows using known (hb, wb).
    """
    hb, wb = mm.shape
    bits = []
    for r in range(hb):
        row = np.asarray(mm[r], dtype=np.uint8)
        c = 0
        while c < wb:
            mode = int(row[c]) & 0x03
            run = 1
            while (c + run) < wb and int(row[c + run]) == mode:
                run += 1
            bits.append(format(mode, "02b"))
            bits.append(_ue_golomb_bits(run - 1))
            c += run

    bitstr = "".join(bits)
    pad = (-len(bitstr)) % 8
    if pad:
        bitstr += "0" * pad
    if not bitstr:
        return b""
    return int(bitstr, 2).to_bytes(len(bitstr) // 8, "big")


def _pack_mode_map_sparse_non3(mm: np.ndarray) -> bytes:
    """
    Pack 2D mode_map assuming mode=3 is common.
    Per row:
      k_non3: ue(v)
      repeat k times:
        col_delta_from_prev_minus1: ue(v)
        mode: 2 bits (0..2)
    """
    hb, wb = mm.shape
    bits = []
    for r in range(hb):
        row = np.asarray(mm[r], dtype=np.uint8)
        cols = np.where(row != 3)[0].astype(np.int32)
        bits.append(_ue_golomb_bits(int(cols.size)))
        prev = -1
        for col in cols.tolist():
            delta = int(col) - prev - 1
            bits.append(_ue_golomb_bits(delta))
            bits.append(format(int(row[col]) & 0x03, "02b"))
            prev = int(col)

    bitstr = "".join(bits)
    pad = (-len(bitstr)) % 8
    if pad:
        bitstr += "0" * pad
    if not bitstr:
        return b""
    return int(bitstr, 2).to_bytes(len(bitstr) // 8, "big")


def _pack_keep_map_binary_runs(mm: np.ndarray) -> bytes:
    """
    Pack binary keep-mask map (nonzero=keep, zero=fallback) using row-wise run lengths.

        Per row:
            start_bit: 1 bit
            run_len_minus1: ue(v)
            run_len_minus1: ue(v)
            ... (values alternate until row is fully reconstructed)
    """
    hb, wb = mm.shape
    bits = []
    for r in range(hb):
        row = (np.asarray(mm[r], dtype=np.uint8) != 0).astype(np.uint8)
        c = 0
        cur = int(row[0]) if wb > 0 else 0
        bits.append("1" if cur != 0 else "0")
        while c < wb:
            run = 1
            while (c + run) < wb and int(row[c + run]) == cur:
                run += 1
            bits.append(_ue_golomb_bits(run - 1))
            c += run
            cur ^= 1

    bitstr = "".join(bits)
    pad = (-len(bitstr)) % 8
    if pad:
        bitstr += "0" * pad
    if not bitstr:
        return b""
    return int(bitstr, 2).to_bytes(len(bitstr) // 8, "big")


def build_header() -> bytes:
    result = bytes()
    result += bytes.fromhex("FF D8")
    result += bytes.fromhex("FF E0 00 10 4A 46 49 46 00")
    result += bytes.fromhex("01 01 01 00 48 00 48 00 00")
    return result


def build_app15_mode_map(
    mode_map: np.ndarray,
    *,
    magic: bytes = b"FJMD",
    version: int = 2,
    block_size: int = 8,
    ratio_thresh: float = 2.0,
    flat_thresh: float = 2.0,
) -> bytes:
    """
        Build APP15 segment(s) that store per-8x8 mode map.

    Marker: FF EF (APP15)
    Payload:
            magic(4) = user-defined 4-byte tag (e.g. b"FJMD" / b"FJPD")
      version(u8)
      block_size(u8) (currently 8)
      Hb(u16be)
      Wb(u16be)
      ratio_thresh(f32be)
      flat_thresh(f32be)
      version=1:
        mode bytes (Hb*Wb) each u8
      version=2:
        chunk_index(u16be)
        chunk_count(u16be)
        mode bytes packed as 2-bit codes (4 blocks per byte), possibly split across multiple APP15 segments
    """
    import struct

    mm = np.asarray(mode_map, dtype=np.uint8)
    if mm.ndim != 2:
        raise ValueError(f"mode_map must be 2D, got shape {mm.shape}")
    if not isinstance(magic, (bytes, bytearray)) or len(magic) != 4:
        raise ValueError("magic must be 4 bytes")
    hb, wb = mm.shape
    if block_size != 8:
        raise ValueError("Only block_size=8 is supported.")
    if hb <= 0 or wb <= 0:
        raise ValueError("mode_map must be non-empty.")

    def _wrap_app15(payload_bytes: bytes) -> bytes:
        seg_len = len(payload_bytes) + 2
        if seg_len > 0xFFFF:
            raise ValueError(f"APP15 segment too large: {seg_len} bytes")
        return bytes.fromhex("FF EF") + seg_len.to_bytes(2, "big") + payload_bytes

    if int(version) == 1:
        payload = bytearray()
        payload += bytes(magic)
        payload += struct.pack(
            ">BBHHff",
            1,
            int(block_size) & 0xFF,
            int(hb) & 0xFFFF,
            int(wb) & 0xFFFF,
            float(ratio_thresh),
            float(flat_thresh),
        )
        payload += mm.tobytes(order="C")
        return _wrap_app15(bytes(payload))

    if int(version) not in (2, 3, 4, 5):
        raise ValueError(f"Unsupported mode_map APP15 version={version}")

    if int(version) == 2:
        # Version 2: pack 2-bit modes into bytes (4 blocks/byte), then split into chunks.
        flat = mm.reshape(-1)
        n = int(flat.size)
        codes = (flat.astype(np.uint8) & 0x03)
        pad = (-n) % 4
        if pad:
            codes = np.pad(codes, (0, pad), mode="constant", constant_values=0)
        quad = codes.reshape(-1, 4).astype(np.uint8)
        packed = (quad[:, 0] | (quad[:, 1] << 2) | (quad[:, 2] << 4) | (quad[:, 3] << 6)).astype(np.uint8)
        packed_bytes = packed.tobytes(order="C")
    else:
        if int(version) == 3:
            # Version 3: row-wise RLE + Exp-Golomb for run lengths.
            packed_bytes = _pack_mode_map_rle_ue(mm)
        elif int(version) == 4:
            # Version 4: sparse coding for non-default (mode != 3) entries.
            packed_bytes = _pack_mode_map_sparse_non3(mm)
        else:
            # Version 5: binary keep-mask run coding.
            packed_bytes = _pack_keep_map_binary_runs(mm)

    # Header: magic+ver+bs+hb+wb+ratio+flat + chunk_index+chunk_count
    header_len = 4 + 1 + 1 + 2 + 2 + 4 + 4 + 2 + 2
    max_payload_len = 0xFFFF - 2  # payload length excluding marker+len itself
    max_data_len = max_payload_len - header_len
    if max_data_len <= 0:
        raise ValueError("APP15 header too large")

    chunk_count = int((len(packed_bytes) + max_data_len - 1) // max_data_len)
    segments = []
    for chunk_index in range(chunk_count):
        start = chunk_index * max_data_len
        end = min(len(packed_bytes), start + max_data_len)
        chunk = packed_bytes[start:end]

        payload = bytearray()
        payload += bytes(magic)
        payload += struct.pack(
            ">BBHHffHH",
            int(version),
            int(block_size) & 0xFF,
            int(hb) & 0xFFFF,
            int(wb) & 0xFFFF,
            float(ratio_thresh),
            float(flat_thresh),
            int(chunk_index) & 0xFFFF,
            int(chunk_count) & 0xFFFF,
        )
        payload += chunk
        segments.append(_wrap_app15(bytes(payload)))

    return b"".join(segments)


def build_quantization_table(table: np.ndarray, table_type: str) -> bytes:
    result = bytes()
    result += bytes.fromhex("FF DB 00 43")

    if table_type == "lum":
        result += bytes.fromhex("00")
    elif table_type == "chrom":
        result += bytes.fromhex("01")
    else:
        sys.exit(f"Error: quantization_table type {table_type} does not exist!")

    zz = zigzag(table.reshape(1, 8, 8))[0]
    for val in zz:
        result += int(val).to_bytes(1, "big")

    return result


def build_start_of_frame(
    color_depth: int,
    image_height: int,
    image_width: int,
    color_components: int,
    sub_sample_mode: str
) -> bytes:
    result = bytes()
    result += bytes.fromhex("FF C0 00 11")
    result += color_depth.to_bytes(1, "big")
    result += image_height.to_bytes(2, "big")
    result += image_width.to_bytes(2, "big")
    result += color_components.to_bytes(1, "big")

    if sub_sample_mode == "4:4:4":
        result += bytes.fromhex("01 11 00")
        result += bytes.fromhex("02 11 01")
        result += bytes.fromhex("03 11 01")
    elif sub_sample_mode == "4:2:0":
        sys.exit("SOF for 4:2:0 is not yet implemented!")
    else:
        sys.exit(f"Error: sub_sampling_mode {sub_sample_mode} is not supported!")

    return result


def _dht_segment_length(tbl: Dict[int, str]) -> int:
    # length includes itself (2 bytes) + ht_info(1) + bits(16) + huffval(N)
    return 2 + 1 + 16 + len(tbl)


def _dht_ht_info(table_name: str) -> bytes:
    ht_info_LUT = {
        "DC_Y": ("0", "0"),
        "AC_Y": ("1", "0"),
        "DC_CbCr": ("0", "1"),
        "AC_CbCr": ("1", "1"),
    }
    result = BitArray()
    result.append("uint:4=" + ht_info_LUT[table_name][0])  # Tc: 0=DC,1=AC
    result.append("uint:4=" + ht_info_LUT[table_name][1])  # Th: table id
    return result.bytes


def _dht_bits_counts(tbl: Dict[int, str]) -> bytes:
    counts = [0] * 16
    for sym, bits in tbl.items():
        if not isinstance(bits, str) or any(ch not in "01" for ch in bits):
            raise ValueError(f"Invalid Huffman bits for sym={sym}: {bits}")
        L = len(bits)
        if L < 1 or L > 16:
            raise ValueError(f"Huffman code length must be 1..16, got {L} for sym={sym}")
        counts[L - 1] += 1
    return bytes(counts)


def _dht_symbols(tbl: Dict[int, str]) -> bytes:
    """
    JPEG canonical Huffman uses HUFFVAL order to assign codes sequentially.
    Use a deterministic canonical order: (code length, symbol).
    """
    items = []
    for sym, bits in tbl.items():
        if not isinstance(sym, int) or sym < 0 or sym > 255:
            raise ValueError(f"Bad symbol: {sym}")
        if not isinstance(bits, str) or any(ch not in "01" for ch in bits):
            raise ValueError(f"Bad bits for {sym}: {bits}")
        items.append((len(bits), sym))

    items.sort(key=lambda x: (x[0], x[1]))
    return bytes([sym for _, sym in items])

def build_huffman_tables(huff_tables: Dict) -> bytes:
    """
    Build DHT segments from huff_tables where each table is:
      tbl: {symbol(int 0..255) -> bitstring(str of '0'/'1')}
    """
    result = bytes()
    table_order = ["DC_Y", "AC_Y", "DC_CbCr", "AC_CbCr"]

    for table_name in table_order:
        if table_name not in huff_tables:
            raise KeyError(f"Missing Huffman table: {table_name}")
        tbl = huff_tables[table_name]

        result += bytes.fromhex("FF C4")
        result += _dht_segment_length(tbl).to_bytes(2, "big")
        result += _dht_ht_info(table_name)
        result += _dht_bits_counts(tbl)
        result += _dht_symbols(tbl)

    return result


def build_start_of_scan(color_components: int) -> bytes:
    result = bytes()
    result += bytes.fromhex("FF DA 00 0C")
    result += color_components.to_bytes(1, "big")
    result += bytes.fromhex("01 00")
    result += bytes.fromhex("02 11")
    result += bytes.fromhex("03 11")
    result += bytes.fromhex("00 3F 00")
    return result


def build_image_data(huffman_scan_bytes: bytes) -> bytes:
    # NOTE: scan_writer_cy already does byte-stuffing (FF->FF00) and byte-alignment padding.
    # Do NOT stuff again here.
    return huffman_scan_bytes


def build_end_of_image() -> bytes:
    return bytes.fromhex("FF D9")


def build_bitstream(
    quantization_table_lum: np.ndarray,
    quantization_table_chrom: np.ndarray,
    image_height: int,
    image_width: int,
    huff_tables: Dict,
    huffman_scan_bytes: bytes,
    mode_map: np.ndarray | None = None,
    predict_mode_map: np.ndarray | None = None,
    predict_override_map: np.ndarray | None = None,
    mode_map_version: int = 2,
    predict_mode_map_version: int = 4,
    predict_override_map_version: int = 4,
    mode_map_ratio_thresh: float = 2.0,
    mode_map_flat_thresh: float = 2.0,
    predict_ratio_thresh: float = 2.0,
    predict_flat_thresh: float = 2.0,
) -> bytes:
    color_depth = 8
    num_color_components = 3
    sub_sample_mode = "4:4:4"

    bytestream = bytes()
    bytestream += build_header()
    if mode_map is not None:
        bytestream += build_app15_mode_map(
            mode_map,
            magic=b"FJMD",
            version=int(mode_map_version),
            ratio_thresh=mode_map_ratio_thresh,
            flat_thresh=mode_map_flat_thresh,
        )
    if predict_mode_map is not None:
        bytestream += build_app15_mode_map(
            predict_mode_map,
            magic=b"FJPD",
            version=int(predict_mode_map_version),
            ratio_thresh=predict_ratio_thresh,
            flat_thresh=predict_flat_thresh,
        )
    if predict_override_map is not None:
        bytestream += build_app15_mode_map(
            predict_override_map,
            magic=b"FJPO",
            version=int(predict_override_map_version),
            ratio_thresh=predict_ratio_thresh,
            flat_thresh=predict_flat_thresh,
        )
    bytestream += build_quantization_table(quantization_table_lum, "lum")
    bytestream += build_quantization_table(quantization_table_chrom, "chrom")
    bytestream += build_start_of_frame(
        color_depth, image_height, image_width, num_color_components, sub_sample_mode
    )
    bytestream += build_huffman_tables(huff_tables)
    bytestream += build_start_of_scan(num_color_components)
    bytestream += build_image_data(huffman_scan_bytes)
    bytestream += build_end_of_image()
    return bytestream
