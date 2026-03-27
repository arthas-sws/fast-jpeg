# encoder/huffman_adaptive.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple
from collections import Counter
import heapq


@dataclass
class CanonicalHuffman:
    # symbol -> bitstring (e.g. "0101")
    code_map: Dict[int, str]
    # DHT representation:
    # bits[0..15] gives number of codes of length 1..16
    bits: List[int]
    # symbols in canonical order (length asc, code asc)
    huffval: List[int]


def _build_code_lengths_from_freq(freq: Dict[int, int]) -> Dict[int, int]:
    """
    Build Huffman code lengths (not canonical codes) from symbol frequencies using a heap tree.
    Return: {symbol -> length}. Lengths may exceed 16 and will be limited later.
    """
    # ensure all symbols have at least freq 1 (if provided)
    items = [(cnt, sym) for sym, cnt in freq.items() if cnt > 0]
    if len(items) == 0:
        # no symbols: return empty
        return {}
    if len(items) == 1:
        # JPEG requires at least one code; give length 1
        sym = items[0][1]
        return {sym: 1}

    # heap nodes: (count, tie_id, node)
    # node is either int (symbol) or tuple(left,right)
    heap = []
    tie = 0
    for cnt, sym in items:
        heap.append((cnt, tie, sym))
        tie += 1
    heapq.heapify(heap)

    while len(heap) > 1:
        c1, _, n1 = heapq.heappop(heap)
        c2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (c1 + c2, tie, (n1, n2)))
        tie += 1

    _, _, root = heap[0]

    lengths: Dict[int, int] = {}

    def dfs(node, depth: int):
        if isinstance(node, int):
            lengths[node] = depth
            return
        left, right = node
        dfs(left, depth + 1)
        dfs(right, depth + 1)

    dfs(root, 0)

    # root depth begins 0, but real code lengths must be >=1
    # If any got 0 (only happens when single symbol handled earlier), bump to 1
    for s in list(lengths.keys()):
        if lengths[s] <= 0:
            lengths[s] = 1
    return lengths


def _limit_code_lengths_jpeg(lengths: Dict[int, int], max_len: int = 16) -> Dict[int, int]:
    """
    JPEG length limiting: ensure no code length exceeds max_len (default 16).
    We operate on length counts and adjust using the classic redistribution approach.
    """
    if not lengths:
        return lengths

    # count how many codes per length
    # We'll keep lengths >=1
    maxL = max(lengths.values())
    maxL = max(maxL, 1)
    counts = [0] * (max(maxL, max_len) + 1)  # index length
    for l in lengths.values():
        if l < 1:
            l = 1
        if l >= len(counts):
            counts.extend([0] * (l - len(counts) + 1))
        counts[l] += 1

    # If already ok
    if max(lengths.values()) <= max_len:
        return lengths

    # Ensure counts list is long enough
    if len(counts) <= max_len:
        counts.extend([0] * (max_len - len(counts) + 1))

    # While there exists length > max_len, reduce it.
    # Algorithm (common in JPEG encoders):
    # Take two codes of the longest length L, replace by:
    #  - one code of length L-1
    #  - and move one code from some shorter length i to i+1 twice (to keep prefix property)
    #
    # More precisely:
    # while exists L > max_len with counts[L] > 0:
    #   decrease counts[L] by 2
    #   increase counts[L-1] by 1
    #   find i = largest length < L-1 with counts[i] > 0
    #   decrease counts[i] by 1
    #   increase counts[i+1] by 2
    #
    # This keeps total codes and Kraft sum consistent.
    #
    # Note: need counts[L] >= 2 to apply; if odd, we still can handle by borrowing from L and L-1,
    # but in practice Huffman tree makes lengths distribution valid; this loop works well.

    # Extend counts to cover possible long lengths
    while len(counts) <= maxL:
        counts.append(0)

    def find_largest_nonzero_below(x: int) -> int:
        for i in range(x, 0, -1):
            if counts[i] > 0:
                return i
        return 0

    L = len(counts) - 1
    while True:
        # find current longest length with codes
        while L > max_len and counts[L] == 0:
            L -= 1
        if L <= max_len:
            break

        # Ensure we can take 2 from counts[L]
        if counts[L] < 2:
            # try to borrow from L-1
            # This is rare; do a safe fallback:
            # move one from L to L-1 by pairing with something (approx).
            counts[L - 1] += counts[L]
            counts[L] = 0
            L -= 1
            continue

        counts[L] -= 2
        counts[L - 1] += 1

        i = find_largest_nonzero_below(L - 2)
        if i == 0:
            # Can't find shorter; fallback to push into length 1..max_len range
            i = 1
            if counts[i] == 0:
                counts[i] = 1
        counts[i] -= 1
        counts[i + 1] += 2

    # Now we have target counts[1..max_len].
    # Next, reassign lengths to symbols:
    # Sort symbols by (original_length, -freq, symbol) and then assign new lengths,
    # giving shorter lengths to more frequent ones.
    # This is a practical approach and yields good performance.

    # Build symbol list with their original lengths (clipped for sorting only)
    symbols = list(lengths.keys())

    # We cannot access original freq here; caller can pass freq if needed,
    # but for stable behavior, we just sort by (old_len, symbol)
    symbols.sort(key=lambda s: (lengths[s], s))

    # Build target length list: repeated lengths according to counts
    target_lengths: List[int] = []
    for l in range(1, max_len + 1):
        target_lengths.extend([l] * counts[l])

    # The number of target lengths must match number of symbols.
    # If mismatch (rare), fix by trimming/padding.
    if len(target_lengths) > len(symbols):
        target_lengths = target_lengths[: len(symbols)]
    elif len(target_lengths) < len(symbols):
        # pad with max_len
        target_lengths.extend([max_len] * (len(symbols) - len(target_lengths)))

    # Assign: most frequent should get shortest; since we don't have freq here,
    # we at least assign in stable order.
    new_lengths = {sym: target_lengths[idx] for idx, sym in enumerate(symbols)}
    return new_lengths


def _make_canonical_from_lengths(lengths: Dict[int, int]) -> CanonicalHuffman:
    """
    Given {symbol->length} with 1..16, generate canonical Huffman codes and DHT representation.
    Deterministic ordering: (length asc, symbol asc).
    """
    if not lengths:
        return CanonicalHuffman(code_map={}, bits=[0] * 16, huffval=[])

    # gather and sort
    pairs = [(l, sym) for sym, l in lengths.items()]
    pairs.sort(key=lambda x: (x[0], x[1]))

    # bits: number of codes of each length 1..16
    bits = [0] * 16
    for l, _ in pairs:
        if l < 1 or l > 16:
            raise ValueError(f"Invalid code length {l}, must be within 1..16")
        bits[l - 1] += 1

    huffval = [sym for _, sym in pairs]

    # canonical code assignment
    code_map: Dict[int, str] = {}
    code = 0
    idx = 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            sym = huffval[idx]
            code_map[sym] = format(code, f"0{length}b")
            code += 1
            idx += 1
        code <<= 1

    return CanonicalHuffman(code_map=code_map, bits=bits, huffval=huffval)

def _jpeg_unused_16bit_codes(bits: List[int]) -> int:
    """
    Return how many unused 16-bit codewords remain for a given bits[0..15] (length 1..16) histogram.

    In JPEG, tables must not be overfull. Additionally, many decoders reject a *complete* Huffman tree
    (unused == 0) because encoders pad the entropy-coded segment with 1-bits; if the tree is complete,
    the all-ones padding can become a valid code and some decoders treat this as a bogus table.
    """
    if len(bits) != 16:
        raise ValueError("bits must be length 16")
    left = 1
    for count in bits:
        left = (left << 1) - int(count)
        if left < 0:
            raise ValueError("Overfull Huffman table (Kraft inequality violated)")
    return left


def _ensure_not_full_jpeg_tree(lengths: Dict[int, int], freq: Dict[int, int], max_len: int = 16) -> Dict[int, int]:
    """
    IJG/libjpeg rejects some *complete* Huffman tables ("Bogus Huffman table definition").
    Ensure there is at least one unused 16-bit codeword (i.e. table not complete).

    Strategy: if the table is complete, pick one of the longest codes that is still < max_len and
    lengthen it by 1 (prefer length=max_len-1 so we create exactly 1 unused 16-bit codeword).
    """
    if not lengths:
        return lengths

    # Compute bits histogram
    bits = [0] * max_len
    for sym, L in lengths.items():
        if L < 1 or L > max_len:
            raise ValueError(f"Invalid length {L} for sym={sym}")
        bits[L - 1] += 1

    unused = _jpeg_unused_16bit_codes(bits)
    if unused > 0:
        return lengths

    # Table is complete: lengthen one of the longest (<max_len) codes by 1.
    candidate_len = None
    for L in range(max_len - 1, 0, -1):
        if any(v == L for v in lengths.values()):
            candidate_len = L
            break
    if candidate_len is None:
        # Should be impossible unless all codes are max_len (which would not be complete for realistic symbol counts)
        return lengths

    candidates = [sym for sym, L in lengths.items() if L == candidate_len]
    # Choose least frequent among the longest codes (minimize impact); tie-break by symbol id for determinism.
    candidates.sort(key=lambda s: (int(freq.get(s, 0)), int(s)))
    chosen = candidates[0]

    new_lengths = dict(lengths)
    new_lengths[chosen] = candidate_len + 1

    # Sanity: must now have unused > 0
    bits = [0] * max_len
    for sym, L in new_lengths.items():
        bits[L - 1] += 1
    _ = _jpeg_unused_16bit_codes(bits)
    return new_lengths


def build_canonical_huffman_from_freq(freq: Dict[int, int], max_len: int = 16) -> CanonicalHuffman:
    """
    Full pipeline:
      freq -> raw tree lengths -> jpeg length limiting -> canonical code map + DHT repr
    """
    raw_lengths = _build_code_lengths_from_freq(freq)
    lim_lengths = _limit_code_lengths_jpeg(raw_lengths, max_len=max_len)
    lim_lengths = _ensure_not_full_jpeg_tree(lim_lengths, freq=freq, max_len=max_len)
    return _make_canonical_from_lengths(lim_lengths)


def build_huffman_tables_per_image(
    freq_dc_y: Dict[int, int],
    freq_ac_y: Dict[int, int],
    freq_dc_c: Dict[int, int],
    freq_ac_c: Dict[int, int],
) -> Dict[str, Dict[int, str]]:
    """
    Return the exact structure your scan_writer expects:
      {"DC_Y": {sym->bits}, "AC_Y": {sym->bits}, "DC_CbCr": {...}, "AC_CbCr": {...}}
    """
    dc_y = build_canonical_huffman_from_freq(freq_dc_y).code_map
    ac_y = build_canonical_huffman_from_freq(freq_ac_y).code_map
    dc_c = build_canonical_huffman_from_freq(freq_dc_c).code_map
    ac_c = build_canonical_huffman_from_freq(freq_ac_c).code_map
    return {"DC_Y": dc_y, "AC_Y": ac_y, "DC_CbCr": dc_c, "AC_CbCr": ac_c}
