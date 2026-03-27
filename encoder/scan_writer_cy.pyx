# encoder/scan_writer_cy.pyx
# cython: language_level=3
# cython: boundscheck=False, wraparound=False, nonecheck=False, cdivision=True

cdef class BitWriterCy:
    cdef bytearray out
    cdef unsigned long long buf
    cdef int nbits

    def __cinit__(self):
        self.out = bytearray()
        self.buf = 0
        self.nbits = 0

    cdef inline void write_bits(self, unsigned int code, int clen):
        """
        Write 'clen' bits of 'code' (MSB-first) into bit buffer,
        flush full bytes to output.
        This writer DOES byte-stuffing (FF -> FF00).

        IMPORTANT FIX:
          After emitting bytes, we MUST drop emitted bits from buf.
          Otherwise buf conceptually grows without bound; with 64-bit overflow
          the remaining bits get corrupted -> standard JPEG decoders show mosaic.
        """
        cdef unsigned int b
        cdef unsigned int mask

        if clen <= 0:
            return

        # Keep only the lowest 'clen' bits of code (safety)
        if clen < 32:
            mask = (1U << clen) - 1U
            code = code & mask
        # else: clen>=32 won't occur in baseline JPEG Huffman, keep as-is

        # Append bits to buffer (MSB-first)
        self.buf = (self.buf << clen) | code
        self.nbits += clen

        # Emit bytes while we have >= 8 bits buffered
        while self.nbits >= 8:
            self.nbits -= 8
            b = <unsigned int>((self.buf >> self.nbits) & 0xFF)
            self.out.append(b)

            # Byte stuffing
            if b == 0xFF:
                self.out.append(0x00)

            # CRITICAL: keep only remaining nbits in buffer
            if self.nbits == 0:
                self.buf = 0
            else:
                self.buf = self.buf & ((1ULL << self.nbits) - 1ULL)

    cdef inline void flush_one(self):
        """
        Pad with 1s to next byte boundary (JPEG common practice).
        """
        cdef int r = self.nbits & 7
        if r:
            self.write_bits((1 << (8 - r)) - 1, 8 - r)

    def get_bytes(self):
        return bytes(self.out)


cdef inline int mag_size(int v):
    cdef int a = v if v >= 0 else -v
    cdef int s = 0
    while a:
        a >>= 1
        s += 1
    return s


cdef inline unsigned int neg_ampl(int v, int size):
    # (2^size - 1 + v), v is negative
    return ((1 << size) - 1 + v)


cdef inline void build_codes_lens(dict huff_tbl, list codes, list lens):
    cdef int sym
    cdef object bitstr
    for sym, bitstr in huff_tbl.items():
        if bitstr:
            codes[sym] = int(bitstr, 2)
            lens[sym]  = len(bitstr)
        else:
            codes[sym] = 0
            lens[sym]  = 0


cdef inline void _check_dc(int size, int diff, list lens, Py_ssize_t blk_idx, const char* name):
    if size < 0 or size > 15:
        raise ValueError(f"{name} DC category out of range: size={size}, diff={diff}, block={blk_idx}")
    if lens[size] == 0:
        raise ValueError(f"{name} DC missing Huffman code: category={size} (lens=0), diff={diff}, block={blk_idx}")


cdef inline void _check_ac_sym(int sym, int run, int size, int v, list lens, Py_ssize_t blk_idx, const char* name):
    if sym < 0 or sym > 255:
        raise ValueError(f"{name} AC sym out of range: sym={sym}, run={run}, size={size}, v={v}, block={blk_idx}")
    if run < 0 or run > 15:
        raise ValueError(f"{name} AC run out of range: run={run}, size={size}, v={v}, block={blk_idx}")
    if size < 0 or size > 15:
        raise ValueError(f"{name} AC size out of range: size={size}, v={v}, run={run}, block={blk_idx}")
    if lens[sym] == 0:
        raise ValueError(f"{name} AC missing Huffman code: sym=0x{sym:02X} (lens=0), run={run}, size={size}, v={v}, block={blk_idx}")


cdef inline void _require_eob_zrl(list ac_lens, const char* name):
    # EOB
    if ac_lens[0x00] == 0:
        raise ValueError(f"{name} AC missing EOB (0x00) Huffman code (lens=0)")
    # ZRL (strongly recommended; JPEG RLE may emit it)
    if ac_lens[0xF0] == 0:
        raise ValueError(f"{name} AC missing ZRL (0xF0) Huffman code (lens=0)")


def build_scan_bytes_444(
    dpcm_y, rle_y,
    dpcm_cb, rle_cb,
    dpcm_cr, rle_cr,
    huff_tables
):
    """
    Returns already byte-stuffed scan bytes.
    NOTE: Since we stuff here, bitstream_builder MUST NOT stuff again.
    """
    cdef BitWriterCy bw = BitWriterCy()
    cdef Py_ssize_t n = len(dpcm_y)
    cdef Py_ssize_t i
    cdef int diff, zr, v, size, sym
    cdef int last_was_eob

    # Build (code,lens) arrays once per call
    cdef list dc_y_codes = [0]*256
    cdef list dc_y_lens  = [0]*256
    cdef list ac_y_codes = [0]*256
    cdef list ac_y_lens  = [0]*256
    cdef list dc_c_codes = [0]*256
    cdef list dc_c_lens  = [0]*256
    cdef list ac_c_codes = [0]*256
    cdef list ac_c_lens  = [0]*256

    build_codes_lens(huff_tables["DC_Y"],     dc_y_codes, dc_y_lens)
    build_codes_lens(huff_tables["AC_Y"],     ac_y_codes, ac_y_lens)
    build_codes_lens(huff_tables["DC_CbCr"],  dc_c_codes, dc_c_lens)
    build_codes_lens(huff_tables["AC_CbCr"],  ac_c_codes, ac_c_lens)

    # --- Must have EOB/ZRL in AC tables ---
    _require_eob_zrl(ac_y_lens, b"Y")
    _require_eob_zrl(ac_c_lens, b"CbCr")

    for i in range(n):
        # ---- Y DC ----
        diff = dpcm_y[i]
        size = mag_size(diff)
        _check_dc(size, diff, dc_y_lens, i, b"Y")
        bw.write_bits(dc_y_codes[size], dc_y_lens[size])
        if size:
            bw.write_bits(diff if diff > 0 else neg_ampl(diff, size), size)

        # ---- Y AC ----
        k = 1  # AC positions 1..63
        last_was_eob = 0
        for zr, v in rle_y[i]:
            if v == 0:
                # v==0 covers EOB (zr==0) and ZRL (zr==15)
                sym = (zr << 4)  # size=0
                _check_ac_sym(sym, zr, 0, v, ac_y_lens, i, b"Y")
                bw.write_bits(ac_y_codes[sym], ac_y_lens[sym])
                if zr == 0:
                    last_was_eob = 1
                    break
                k += 16
            else:
                last_was_eob = 0
                size = mag_size(v)
                sym = (zr << 4) | size
                _check_ac_sym(sym, zr, size, v, ac_y_lens, i, b"Y")
                bw.write_bits(ac_y_codes[sym], ac_y_lens[sym])
                bw.write_bits(v if v > 0 else neg_ampl(v, size), size)
                k += zr + 1
            if k > 64:
                raise ValueError(f"Y AC RLE overflow: k={k} > 64, block={i}")

        # 强制补 EOB，确保块结束（但满块 k=63 时不需要 EOB）
        if last_was_eob == 0 and k <= 63:
            _check_ac_sym(0x00, 0, 0, 0, ac_y_lens, i, b"Y")
            bw.write_bits(ac_y_codes[0x00], ac_y_lens[0x00])

        # ---- Cb DC ----
        diff = dpcm_cb[i]
        size = mag_size(diff)
        _check_dc(size, diff, dc_c_lens, i, b"CbCr")
        bw.write_bits(dc_c_codes[size], dc_c_lens[size])
        if size:
            bw.write_bits(diff if diff > 0 else neg_ampl(diff, size), size)

        # ---- Cb AC ----
        k = 1  # AC positions 1..63
        last_was_eob = 0
        for zr, v in rle_cb[i]:
            if v == 0:
                sym = (zr << 4)
                _check_ac_sym(sym, zr, 0, v, ac_c_lens, i, b"CbCr")
                bw.write_bits(ac_c_codes[sym], ac_c_lens[sym])
                if zr == 0:
                    last_was_eob = 1
                    break
                k += 16
            else:
                last_was_eob = 0
                size = mag_size(v)
                sym = (zr << 4) | size
                _check_ac_sym(sym, zr, size, v, ac_c_lens, i, b"CbCr")
                bw.write_bits(ac_c_codes[sym], ac_c_lens[sym])
                bw.write_bits(v if v > 0 else neg_ampl(v, size), size)
                k += zr + 1
            if k > 64:
                raise ValueError(f"CbCr AC RLE overflow: k={k} > 64, block={i}")

        if last_was_eob == 0 and k <= 63:
            _check_ac_sym(0x00, 0, 0, 0, ac_c_lens, i, b"CbCr")
            bw.write_bits(ac_c_codes[0x00], ac_c_lens[0x00])

        # ---- Cr DC ----
        diff = dpcm_cr[i]
        size = mag_size(diff)
        _check_dc(size, diff, dc_c_lens, i, b"CbCr")
        bw.write_bits(dc_c_codes[size], dc_c_lens[size])
        if size:
            bw.write_bits(diff if diff > 0 else neg_ampl(diff, size), size)

        # ---- Cr AC ----
        k = 1  # AC positions 1..63
        last_was_eob = 0
        for zr, v in rle_cr[i]:
            if v == 0:
                sym = (zr << 4)
                _check_ac_sym(sym, zr, 0, v, ac_c_lens, i, b"CbCr")
                bw.write_bits(ac_c_codes[sym], ac_c_lens[sym])
                if zr == 0:
                    last_was_eob = 1
                    break
                k += 16
            else:
                last_was_eob = 0
                size = mag_size(v)
                sym = (zr << 4) | size
                _check_ac_sym(sym, zr, size, v, ac_c_lens, i, b"CbCr")
                bw.write_bits(ac_c_codes[sym], ac_c_lens[sym])
                bw.write_bits(v if v > 0 else neg_ampl(v, size), size)
                k += zr + 1
            if k > 64:
                raise ValueError(f"CbCr AC RLE overflow: k={k} > 64, block={i}")

        if last_was_eob == 0 and k <= 63:
            _check_ac_sym(0x00, 0, 0, 0, ac_c_lens, i, b"CbCr")
            bw.write_bits(ac_c_codes[0x00], ac_c_lens[0x00])

    bw.flush_one()
    return bw.get_bytes()
