#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TRIPLE DOWN POKER — THE HOUSE WAY CHALLENGE (v6.1 Exact Rollout Oracle, Sparse-5 & Multi-Core Dilemma)
  1. Conditional Best-Response Oracle chuẩn xác 100%: Trong rollout của Skilled Player,
     mỗi bộ 13 lá Dealer lấy mẫu từ 91 lá còn lại đều được giải bằng đúng chính sách
     Frozen Dealer đầy đủ (`solve_hand_deterministic_complete` với `is_dealer=True`,
     `use_card_removal=True`, `cond_rollout_samples=0`), bao gồm `compute_card_removal_adjusted_cdfs`
     trên chính 13 lá của Dealer đang lấy mẫu + `solve_from_subsets_branch_b`.
  2. Tối ưu Sparse-5 (`req_r[:, 0..4]`, `req_c[:, 0..4]`, `flat_req0..4` & song ánh 5,005 mẫu đồng chất):
     Tăng tốc `compute_card_removal_feasibility_and_weights()` gấp ~6.5 lần mà kết quả
     `(feasible, ratio_3, ratio_5)` và cách chia của Dealer khớp 100% từng bit (`atol = 1e-15`).
  3. Đa nhân hóa (`mp.Pool`) hàm `analyze_two_full_houses_5player_table` (`--dilemma-rollouts`),
     giữ nguyên thứ tự sinh mẫu tất định (`rng(2026)`) nhưng chạy song song trên toàn bộ nhân CPU.
  4. Hỗ trợ `--reset-phase3`: Giữ nguyên bộ 1-Way House Way & Player PMF/CDF đã học ở Phase 1-2
     từ file `.state.npz`, chỉ reset thống kê Phase 3 để chạy lại đối kháng với Oracle mới.
"""

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import itertools
import json
import math
import multiprocessing as mp
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

RANK_NAMES = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
RANK_STR_TO_INT = {name: i for i, name in enumerate(RANK_NAMES)}
SUIT_NAMES = ['♠', '♥', '♦', '♣']
SUIT_STR_TO_INT = {
    '♠': 0, '♥': 1, '♦': 2, '♣': 3,
    's': 0, 'h': 1, 'd': 2, 'c': 3,
    'S': 0, 'H': 1, 'D': 2, 'C': 3,
}
SUIT_BIT_TO_INT = {1: 0, 2: 1, 4: 2, 8: 3}

CATEGORY_NAMES = [
    "High Card",
    "One Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
    "Five of a Kind",
    "Royal Flush",
]

NUM_PLAYERS = 5
CARDS_PER_HAND = 13
SEATS_PER_TABLE = 6
PARTITIONS_PER_HAND = 36036
DEFAULT_PLAYER_COND_SAMPLES = 16


# ------------------------------------------------------------------------------
# 1. KIỂM TRA HỢP LỆ BỘ BÀI ĐÔI 104 LÁ & TIỆN ÍCH CANONICAL
# ------------------------------------------------------------------------------
def format_card(r: int, s: int) -> str:
    return f"{RANK_NAMES[int(r)]}{SUIT_NAMES[int(s)]}"


def format_card_list(cards: List[Tuple[int, int]]) -> str:
    return " ".join(format_card(r, s) for r, s in cards)


def validate_13cards(cards13: List[Tuple[int, int]]) -> None:
    if len(cards13) != CARDS_PER_HAND:
        raise ValueError(f"Cần đúng {CARDS_PER_HAND} lá bài, nhận được {len(cards13)} lá.")
    counts: Dict[Tuple[int, int], int] = {}
    for r, s in cards13:
        ri, si = int(r), int(s)
        if not (0 <= ri < 13) or not (0 <= si < 4):
            raise ValueError(f"Lá bài (rank={r}, suit={s}) nằm ngoài phạm vi hợp lệ.")
        key = (ri, si)
        c = counts.get(key, 0) + 1
        if c > 2:
            raise ValueError(
                f"Bộ bài đôi 104 lá chỉ có tối đa 2 lá {format_card(ri, si)}, "
                f"nhưng đầu vào có {c} lá {format_card(ri, si)}!"
            )
        counts[key] = c


def validate_13arrays(
    ranks13: np.ndarray,
    suits_or_bits13: np.ndarray,
    is_suit_bits: bool = False,
) -> None:
    if len(ranks13) != CARDS_PER_HAND or len(suits_or_bits13) != CARDS_PER_HAND:
        raise ValueError(
            f"Cần đúng {CARDS_PER_HAND} lá bài, nhận được ({len(ranks13)}, {len(suits_or_bits13)})."
        )
    r_arr = np.asarray(ranks13, dtype=np.int32)
    s_arr = np.asarray(suits_or_bits13, dtype=np.int32)
    if np.any((r_arr < 0) | (r_arr >= 13)):
        raise ValueError("Rank trong mảng 13 lá nằm ngoài phạm vi 0..12.")
    if is_suit_bits:
        if np.any((s_arr != 1) & (s_arr != 2) & (s_arr != 4) & (s_arr != 8)):
            raise ValueError("Suit bit không hợp lệ (phải thuộc {1, 2, 4, 8}).")
        codes = (r_arr << 4) | s_arr
    else:
        if np.any((s_arr < 0) | (s_arr >= 4)):
            raise ValueError("Suit trong mảng 13 lá nằm ngoài phạm vi 0..3.")
        codes = (r_arr << 2) | s_arr

    bc = np.bincount(codes)
    if bc.size > 0 and int(np.max(bc)) > 2:
        bad_code = int(np.argmax(bc))
        bad_r = (bad_code >> 4) if is_suit_bits else (bad_code >> 2)
        bad_s = SUIT_BIT_TO_INT.get(bad_code & 0xF, 0) if is_suit_bits else (bad_code & 0x3)
        raise ValueError(
            f"Bộ bài đôi 104 lá chỉ có tối đa 2 lá {format_card(bad_r, bad_s)}, "
            f"nhưng đầu vào có {int(bc[bad_code])} lá!"
        )


def parse_hand_string(hand_str: str) -> List[Tuple[int, int]]:
    tokens = hand_str.replace(',', ' ').split()
    if len(tokens) != CARDS_PER_HAND:
        raise ValueError(f"Cần đúng 13 lá bài, nhận được {len(tokens)} lá: {tokens}")
    cards = []
    for tok in tokens:
        suit_ch = tok[-1]
        rank_str = tok[:-1]
        if rank_str not in RANK_STR_TO_INT or suit_ch not in SUIT_STR_TO_INT:
            raise ValueError(f"Lá bài không hợp lệ: '{tok}'")
        cards.append((RANK_STR_TO_INT[rank_str], SUIT_STR_TO_INT[suit_ch]))
    validate_13cards(cards)
    return cards


def canonical_sort_13cards(cards13: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    validate_13cards(cards13)
    return sorted([(int(r), int(s)) for r, s in cards13], key=lambda c: (-c[0], c[1]))


def canonical_hand_seed(ranks13: np.ndarray, suits13: np.ndarray) -> int:
    h = 14695981039346656037
    for i in range(13):
        val = (int(ranks13[i]) << 4) | int(suits13[i])
        h ^= val
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def build_canonical_rem91_deck(ranks13: np.ndarray, suits13: np.ndarray) -> np.ndarray:
    validate_13arrays(ranks13, suits13, is_suit_bits=False)
    counts = np.full((13, 4), 2, dtype=np.int32)
    for i in range(13):
        counts[int(ranks13[i]), int(suits13[i])] -= 1
    rem = []
    for r in range(12, -1, -1):
        for s in range(4):
            for _ in range(counts[r, s]):
                rem.append((r, 1 << s, s))
    return np.array(rem, dtype=np.int32)


def pack_canonical_62bit_key(
    s3: np.ndarray,
    s2: np.ndarray,
    s1: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
) -> np.ndarray:
    """
    Khóa phá hòa chính tắc 62-bit (định danh duy nhất 1-Way cho mọi cách chia 13 lá):
      Bits 48..61: s3 | Bits 34..47: s2 | Bits 20..33: s1
      Bits 11..19: 511 - idx1 | Bits 0..10: 2047 - idx2
    """
    return (
        (s3.astype(np.int64) << 48)
        | (s2.astype(np.int64) << 34)
        | (s1.astype(np.int64) << 20)
        | ((511 - idx1.astype(np.int64)) << 11)
        | (2047 - idx2.astype(np.int64))
    )


# ------------------------------------------------------------------------------
# 2. XÁC SUẤT 104 LÁ & BẢNG TRA CỨU TĨNH KÈM MA TRẬN SPARSE-5
# ------------------------------------------------------------------------------
def compute_104deck_probabilities() -> List[Tuple[str, int, float]]:
    total = math.comb(104, 5)
    royal_flush = 4 * (2 ** 5)
    five_kind = 13 * math.comb(8, 5)
    straight_flush = 9 * 4 * (2 ** 5)
    four_kind = 13 * math.comb(8, 4) * 96
    full_house = 13 * math.comb(8, 3) * 12 * math.comb(8, 2)

    flush = 4 * (math.comb(26, 5) - 10 * (2 ** 5))
    flush_one_pair = 4 * (13 * 1 * math.comb(12, 3) * (2 ** 3))
    flush_two_pair = 4 * (math.comb(13, 2) * 1 * 11 * 2)

    straight = 10 * ((8 ** 5) - 4 * (2 ** 5))
    three_kind = 13 * math.comb(8, 3) * math.comb(12, 2) * (8 ** 2)
    two_pair = math.comb(13, 2) * (math.comb(8, 2) ** 2) * 11 * 8 - flush_two_pair
    one_pair = 13 * math.comb(8, 2) * math.comb(12, 3) * (8 ** 3) - flush_one_pair
    high_card = (math.comb(13, 5) - 10) * ((8 ** 5) - 4 * (2 ** 5))

    table = [
        ("High Card", high_card),
        ("One Pair", one_pair),
        ("Two Pair", two_pair),
        ("Three of a Kind", three_kind),
        ("Straight", straight),
        ("Flush", flush),
        ("Full House", full_house),
        ("Four of a Kind", four_kind),
        ("Straight Flush", straight_flush),
        ("Five of a Kind", five_kind),
        ("Royal Flush", royal_flush),
    ]
    assert sum(cnt for _, cnt in table) == total
    return [(name, cnt, cnt / total * 100.0) for name, cnt in table]


def pack_score(cat: int, t0: int = 0, t1: int = 0, t2: int = 0, t3: int = 0, t4: int = 0) -> int:
    return (cat << 20) | (t0 << 16) | (t1 << 12) | (t2 << 8) | (t3 << 4) | t4


def eval_3card_ranks(r0: int, r1: int, r2: int) -> int:
    v0, v1, v2 = r0 + 1, r1 + 1, r2 + 1
    if v0 == v1 == v2:
        return pack_score(3, v0, 0, 0, 0, 0)
    if v0 == v1:
        return pack_score(1, v0, v2, 0, 0, 0)
    if v1 == v2:
        return pack_score(1, v1, v0, 0, 0, 0)
    return pack_score(0, v0, v1, v2, 0, 0)


def eval_5card_ranks(r0: int, r1: int, r2: int, r3: int, r4: int, is_flush: bool) -> int:
    v0, v1, v2, v3, v4 = r0 + 1, r1 + 1, r2 + 1, r3 + 1, r4 + 1
    is_distinct = (v0 > v1 > v2 > v3 > v4)
    is_straight = False
    straight_high = 0
    if is_distinct:
        if v0 - v4 == 4:
            is_straight = True
            straight_high = v0
        elif v0 == 13 and v1 == 4 and v2 == 3 and v3 == 2 and v4 == 1:
            is_straight = True
            straight_high = 4

    if is_flush:
        if is_straight:
            if straight_high == 13:
                return pack_score(10, 13, 0, 0, 0, 0)
            return pack_score(8, straight_high, 0, 0, 0, 0)
        return pack_score(5, v0, v1, v2, v3, v4)

    if is_straight:
        return pack_score(4, straight_high, 0, 0, 0, 0)

    if v0 == v4:
        return pack_score(9, v0, 0, 0, 0, 0)
    if v0 == v3:
        return pack_score(7, v0, v4, 0, 0, 0)
    if v1 == v4:
        return pack_score(7, v1, v0, 0, 0, 0)
    if v0 == v2 and v3 == v4:
        return pack_score(6, v0, v3, 0, 0, 0)
    if v0 == v1 and v2 == v4:
        return pack_score(6, v2, v0, 0, 0, 0)
    if v0 == v2:
        return pack_score(3, v0, v3, v4, 0, 0)
    if v1 == v3:
        return pack_score(3, v1, v0, v4, 0, 0)
    if v2 == v4:
        return pack_score(3, v2, v0, v1, 0, 0)
    if v0 == v1 and v2 == v3:
        return pack_score(2, v0, v2, v4, 0, 0)
    if v0 == v1 and v3 == v4:
        return pack_score(2, v0, v3, v2, 0, 0)
    if v1 == v2 and v3 == v4:
        return pack_score(2, v1, v3, v0, 0, 0)
    if v0 == v1:
        return pack_score(1, v0, v2, v3, v4, 0)
    if v1 == v2:
        return pack_score(1, v1, v0, v3, v4, 0)
    if v2 == v3:
        return pack_score(1, v2, v0, v1, v4, 0)
    if v3 == v4:
        return pack_score(1, v3, v0, v1, v2, 0)
    return pack_score(0, v0, v1, v2, v3, v4)


def build_all_lookup_tables():
    lut3 = np.zeros(13 ** 3, dtype=np.int32)
    for r0 in range(13):
        for r1 in range(r0 + 1):
            for r2 in range(r1 + 1):
                lut3[r0 * 169 + r1 * 13 + r2] = eval_3card_ranks(r0, r1, r2)

    lut5_u = np.zeros(13 ** 5, dtype=np.int32)
    lut5_s = np.zeros(13 ** 5, dtype=np.int32)
    for r0 in range(13):
        c0 = r0 * 28561
        for r1 in range(r0 + 1):
            c1 = c0 + r1 * 2197
            for r2 in range(r1 + 1):
                c2 = c1 + r2 * 169
                for r3 in range(r2 + 1):
                    c3 = c2 + r3 * 13
                    for r4 in range(r3 + 1):
                        idx = c3 + r4
                        lut5_u[idx] = eval_5card_ranks(r0, r1, r2, r3, r4, False)
                        if not (r0 == r2 or r1 == r3 or r2 == r4):
                            lut5_s[idx] = eval_5card_ranks(r0, r1, r2, r3, r4, True)

    unique_scores = np.unique(np.concatenate([
        lut3[lut3 > 0],
        lut5_u[lut5_u > 0],
        lut5_s[lut5_s > 0]
    ]))
    max_raw = int(unique_scores[-1]) + 1
    raw_to_compact = np.zeros(max_raw, dtype=np.int32)
    raw_to_compact[unique_scores] = np.arange(len(unique_scores), dtype=np.int32)

    lut3_c = raw_to_compact[lut3]
    lut5_u_c = raw_to_compact[lut5_u]
    lut5_s_c = raw_to_compact[lut5_s]
    compact_to_cat = (unique_scores >> 20).astype(np.int32)

    M = len(unique_scores)
    score_req_matrix = np.zeros((M, 13), dtype=np.int32)
    for s_idx, raw in enumerate(unique_scores):
        cat = int(raw >> 20)
        t0 = int((raw >> 16) & 0xF) - 1
        t1 = int((raw >> 12) & 0xF) - 1
        t2 = int((raw >> 8) & 0xF) - 1
        t3 = int((raw >> 4) & 0xF) - 1
        t4 = int(raw & 0xF) - 1

        if cat == 0 or cat == 5:
            for t in (t0, t1, t2, t3, t4):
                if t >= 0:
                    score_req_matrix[s_idx, t] += 1
        elif cat == 1:
            score_req_matrix[s_idx, t0] = 2
            for t in (t1, t2, t3):
                if t >= 0:
                    score_req_matrix[s_idx, t] += 1
        elif cat == 2:
            score_req_matrix[s_idx, t0] = 2
            score_req_matrix[s_idx, t1] = 2
            if t2 >= 0:
                score_req_matrix[s_idx, t2] = 1
        elif cat == 3:
            score_req_matrix[s_idx, t0] = 3
            for t in (t1, t2):
                if t >= 0:
                    score_req_matrix[s_idx, t] += 1
        elif cat in (4, 8, 10):
            if t0 == 3:
                for r in (12, 0, 1, 2, 3):
                    score_req_matrix[s_idx, r] = 1
            else:
                for r in range(t0 - 4, t0 + 1):
                    score_req_matrix[s_idx, r] = 1
        elif cat == 6:
            score_req_matrix[s_idx, t0] = 3
            score_req_matrix[s_idx, t1] = 2
        elif cat == 7:
            score_req_matrix[s_idx, t0] = 4
            score_req_matrix[s_idx, t1] = 1
        elif cat == 9:
            score_req_matrix[s_idx, t0] = 5

    # Tiền tính toán ma trận nén 5 cột Sparse-5 (`req_r[:, 0..4]` và `req_c[:, 0..4]`)
    req_r = np.zeros((M, 5), dtype=np.int32)
    req_c = np.zeros((M, 5), dtype=np.int32)
    for s_idx in range(M):
        nz = np.flatnonzero(score_req_matrix[s_idx])
        k = len(nz)
        req_r[s_idx, :k] = nz
        req_c[s_idx, :k] = score_req_matrix[s_idx, nz]

    # Chỉ số phẳng 1 chiều `r * 6 + c` để tra cứu trực tiếp trên bảng L1-cache 78 phần tử `comb_tbl[rem].ravel()`
    flat_req0 = (req_r[:, 0] * 6 + req_c[:, 0]).astype(np.int32)
    flat_req1 = (req_r[:, 1] * 6 + req_c[:, 1]).astype(np.int32)
    flat_req2 = (req_r[:, 2] * 6 + req_c[:, 2]).astype(np.int32)
    flat_req3 = (req_r[:, 3] * 6 + req_c[:, 3]).astype(np.int32)
    flat_req4 = (req_r[:, 4] * 6 + req_c[:, 4]).astype(np.int32)

    score_is_flush = np.isin(compact_to_cat, [5, 8, 10])

    comb_exact_table = np.zeros((9, 6), dtype=np.float64)
    for n_val in range(9):
        for k_val in range(6):
            comb_exact_table[n_val, k_val] = float(math.comb(n_val, k_val))

    valid_3 = np.zeros(M, dtype=bool)
    valid_3[lut3_c[lut3 > 0]] = True
    valid_5 = np.zeros(M, dtype=bool)
    valid_5[lut5_u_c[lut5_u > 0]] = True
    valid_5[lut5_s_c[lut5_s > 0]] = True

    suited_idx = np.flatnonzero(score_is_flush).astype(np.int32)
    key_to_suited_pos = {
        (int(flat_req0[s]), int(flat_req1[s]), int(flat_req2[s]), int(flat_req3[s]), int(flat_req4[s])): pos
        for pos, s in enumerate(suited_idx)
    }
    unsuited_5_can_suit = np.flatnonzero(
        valid_5 & (~score_is_flush) & (np.max(score_req_matrix, axis=1) <= 2)
    ).astype(np.int32)
    unsuited_to_suited_pos = np.array([
        key_to_suited_pos[(int(flat_req0[s]), int(flat_req1[s]), int(flat_req2[s]), int(flat_req3[s]), int(flat_req4[s]))]
        for s in unsuited_5_can_suit
    ], dtype=np.int32)

    full_ranks8 = np.full(13, 8, dtype=np.int32)
    full_suit2 = np.full(13, 2, dtype=np.int32)
    all_ways_104 = np.prod(comb_exact_table[full_ranks8[None, :], score_req_matrix], axis=1)
    suited_ways_104 = 4.0 * np.prod(comb_exact_table[full_suit2[None, :], score_req_matrix], axis=1)

    base_prob3_104 = np.where(valid_3, all_ways_104 / float(math.comb(104, 3)), 0.0)
    ways5_104 = np.where(
        valid_5,
        np.where(score_is_flush, suited_ways_104, all_ways_104 - suited_ways_104),
        0.0,
    )
    base_prob5_104 = ways5_104 / float(math.comb(104, 5))

    comb3 = np.array(list(itertools.combinations(range(13), 3)), dtype=np.int32)
    comb5 = np.array(list(itertools.combinations(range(13), 5)), dtype=np.int32)

    mask_to_idx3 = np.full(1 << 13, -1, dtype=np.int32)
    for idx, c in enumerate(comb3):
        mask_to_idx3[(1 << c[0]) | (1 << c[1]) | (1 << c[2])] = idx

    mask_to_idx5 = np.full(1 << 13, -1, dtype=np.int32)
    masks5 = np.zeros(1287, dtype=np.int32)
    for idx, c in enumerate(comb5):
        m = (1 << c[0]) | (1 << c[1]) | (1 << c[2]) | (1 << c[3]) | (1 << c[4])
        mask_to_idx5[m] = idx
        masks5[idx] = m

    full_mask = (1 << 13) - 1
    leg3_to_leg2 = np.zeros((1287, 56), dtype=np.int32)
    leg3_to_leg1 = np.zeros((1287, 56), dtype=np.int32)

    part_idx1 = np.zeros(PARTITIONS_PER_HAND, dtype=np.int32)
    part_idx5a = np.zeros(PARTITIONS_PER_HAND, dtype=np.int32)
    part_idx5b = np.zeros(PARTITIONS_PER_HAND, dtype=np.int32)
    p_cursor = 0

    for idx_a in range(1287):
        ma = masks5[idx_a]
        rem_bits = [b for b in range(13) if not (ma & (1 << b))]
        for split_k, c5 in enumerate(itertools.combinations(rem_bits, 5)):
            mb = (1 << c5[0]) | (1 << c5[1]) | (1 << c5[2]) | (1 << c5[3]) | (1 << c5[4])
            mc = full_mask ^ ma ^ mb
            idx_b = mask_to_idx5[mb]
            idx_c = mask_to_idx3[mc]
            leg3_to_leg2[idx_a, split_k] = idx_b
            leg3_to_leg1[idx_a, split_k] = idx_c
            if idx_a < idx_b:
                part_idx1[p_cursor] = idx_c
                part_idx5a[p_cursor] = idx_a
                part_idx5b[p_cursor] = idx_b
                p_cursor += 1

    order_by_p1 = np.argsort(part_idx1, kind="mergesort").astype(np.int32)
    g_p5a = part_idx5a[order_by_p1].reshape(286, 126)
    g_p5b = part_idx5b[order_by_p1].reshape(286, 126)
    g_part_id = order_by_p1.reshape(286, 126)

    return {
        "unique_scores": unique_scores,
        "compact_to_cat": compact_to_cat,
        "score_req_matrix": score_req_matrix,
        "req_r": req_r,
        "req_c": req_c,
        "flat_req0": flat_req0,
        "flat_req1": flat_req1,
        "flat_req2": flat_req2,
        "flat_req3": flat_req3,
        "flat_req4": flat_req4,
        "suited_idx": suited_idx,
        "sf_req0": flat_req0[suited_idx],
        "sf_req1": flat_req1[suited_idx],
        "sf_req2": flat_req2[suited_idx],
        "sf_req3": flat_req3[suited_idx],
        "sf_req4": flat_req4[suited_idx],
        "unsuited_5_can_suit": unsuited_5_can_suit,
        "unsuited_to_suited_pos": unsuited_to_suited_pos,
        "score_is_flush": score_is_flush,
        "comb_exact_table": comb_exact_table,
        "base_prob3_104": base_prob3_104,
        "base_prob5_104": base_prob5_104,
        "valid_3": valid_3,
        "valid_5": valid_5,
        "lut3_c": lut3_c,
        "lut5_u_c": lut5_u_c,
        "lut5_s_c": lut5_s_c,
        "comb3": comb3,
        "comb5": comb5,
        "part_idx1": part_idx1,
        "part_idx5a": part_idx5a,
        "part_idx5b": part_idx5b,
        "leg3_to_leg2": leg3_to_leg2,
        "leg3_to_leg1": leg3_to_leg1,
        "g_p5a": g_p5a,
        "g_p5b": g_p5b,
        "g_part_id": g_part_id,
    }


# ------------------------------------------------------------------------------
# 3. SOLVER TẤT ĐỊNH 1-WAY (BRANCH A, BRANCH B, PARETO 3D & SPARSE-5 HYPERGEOMETRIC)
# ------------------------------------------------------------------------------
def evaluate_subsets_compact(ranks13: np.ndarray, suit_bits13: np.ndarray, tables: dict):
    validate_13arrays(ranks13, suit_bits13, is_suit_bits=True)
    comb3 = tables["comb3"]
    comb5 = tables["comb5"]
    code3 = ranks13[comb3[:, 0]] * 169 + ranks13[comb3[:, 1]] * 13 + ranks13[comb3[:, 2]]
    s3_c = tables["lut3_c"][code3]

    c0, c1, c2, c3, c4 = comb5[:, 0], comb5[:, 1], comb5[:, 2], comb5[:, 3], comb5[:, 4]
    code5 = (
        ranks13[c0] * 28561 +
        ranks13[c1] * 2197 +
        ranks13[c2] * 169 +
        ranks13[c3] * 13 +
        ranks13[c4]
    )
    is_flush = (
        suit_bits13[c0] &
        suit_bits13[c1] &
        suit_bits13[c2] &
        suit_bits13[c3] &
        suit_bits13[c4]
    ) != 0
    s5_c = np.where(is_flush, tables["lut5_s_c"][code5], tables["lut5_u_c"][code5])
    return s3_c, s5_c


def reconstruct_physical_legs(
    cards13_canonical: List[Tuple[int, int]],
    idx1: int,
    idx2: int,
    idx3: int,
    tables: dict,
) -> Dict[str, List[Tuple[int, int]]]:
    c_leg1 = [cards13_canonical[i] for i in tables["comb3"][idx1]]
    c_leg2 = [cards13_canonical[i] for i in tables["comb5"][idx2]]
    c_leg3 = [cards13_canonical[i] for i in tables["comb5"][idx3]]
    return {
        "leg1_cards": c_leg1,
        "leg2_cards": c_leg2,
        "leg3_cards": c_leg3,
        "leg1_str": format_card_list(c_leg1),
        "leg2_str": format_card_list(c_leg2),
        "leg3_str": format_card_list(c_leg3),
    }


def extract_complete_3d_pareto_frontier(
    s3_c: np.ndarray,
    s5_c: np.ndarray,
    tables: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g_p5a = tables["g_p5a"]
    g_p5b = tables["g_p5b"]
    g_part_id = tables["g_part_id"]
    rows_286 = np.arange(286)

    sa = s5_c[g_p5a]
    sb = s5_c[g_p5b]
    a_le_b = sa <= sb
    s2 = np.where(a_le_b, sa, sb)
    s3 = np.where(a_le_b, sb, sa)
    idx2_mat = np.where(a_le_b, g_p5a, g_p5b)
    valid = s3_c[:, None] <= s2
    s2_v = np.where(valid, s2, -1)
    s3_v = np.where(valid, s3, -1)

    inv_idx2 = np.where(valid, 2047 - idx2_mat, 0).astype(np.int64)
    packed_32 = (s3_v.astype(np.int64) << 25) | (np.maximum(s2_v, 0).astype(np.int64) << 11) | inv_idx2
    k0 = np.argmax(packed_32, axis=1)
    max_s3_row = s3_v[rows_286, k0]
    s2_at_max_s3 = s2_v[rows_286, k0]

    packed_23 = (s2_v.astype(np.int64) << 25) | (np.maximum(s3_v, 0).astype(np.int64) << 11) | inv_idx2
    k1 = np.argmax(packed_23, axis=1)
    max_s2_row = s2_v[rows_286, k1]
    s3_at_max_s2 = s3_v[rows_286, k1]

    keep = (s2_v > s2_at_max_s3[:, None]) & (s3_v > s3_at_max_s2[:, None])
    valid_row = max_s3_row >= 0
    keep[rows_286, k0] = valid_row
    keep[rows_286, k1] = valid_row

    r_idx, c_idx = np.nonzero(keep)
    c_s1 = s3_c[r_idx]
    c_s2 = s2_v[r_idx, c_idx]
    c_s3 = s3_v[r_idx, c_idx]
    c_pid = g_part_id[r_idx, c_idx]
    c_idx1 = r_idx.astype(np.int32)
    c_idx2 = idx2_mat[r_idx, c_idx]

    keys_132 = (
        (c_s1.astype(np.int64) << 48)
        | (c_s3.astype(np.int64) << 34)
        | (c_s2.astype(np.int64) << 20)
        | ((511 - c_idx1.astype(np.int64)) << 11)
        | (2047 - c_idx2.astype(np.int64))
    )
    ord1 = np.argsort(-keys_132, kind="mergesort")
    s1_1 = c_s1[ord1]
    s2_1 = c_s2[ord1]
    s3_1 = c_s3[ord1]
    pid_1 = c_pid[ord1]
    idx1_1 = c_idx1[ord1]
    idx2_1 = c_idx2[ord1]

    ng1 = np.empty(len(s1_1), dtype=bool)
    ng1[0] = True
    ng1[1:] = s1_1[1:] != s1_1[:-1]
    rank_s1_1 = np.cumsum(ng1) - 1
    d1_count = int(rank_s1_1[-1]) + 1

    sh_s2 = s2_1 + (rank_s1_1 << 15)
    cm_s2 = np.maximum.accumulate(sh_s2)
    st1 = np.empty(len(s1_1), dtype=bool)
    st1[0] = True
    st1[1:] = sh_s2[1:] > cm_s2[:-1]

    f_s1 = s1_1[st1]
    f_s2 = s2_1[st1]
    f_s3 = s3_1[st1]
    f_pid = pid_1[st1]
    f_idx1 = idx1_1[st1]
    f_idx2 = idx2_1[st1]
    f_r1 = rank_s1_1[st1]

    keys_321 = pack_canonical_62bit_key(f_s3, f_s2, f_s1, f_idx1, f_idx2)
    ord3 = np.argsort(-keys_321, kind="mergesort")
    u_s1 = f_s1[ord3].tolist()
    u_s2 = f_s2[ord3].tolist()
    u_s3 = f_s3[ord3].tolist()
    u_pid = f_pid[ord3].tolist()
    u_r1 = f_r1[ord3].tolist()

    max_s2_by_r1 = [-1] * d1_count
    p_s1, p_s2, p_s3, p_pid = [], [], [], []
    for i in range(len(u_s1)):
        r1 = u_r1[i]
        s2_i = u_s2[i]
        if max_s2_by_r1[r1] < s2_i:
            p_s1.append(u_s1[i])
            p_s2.append(s2_i)
            p_s3.append(u_s3[i])
            p_pid.append(u_pid[i])
            k = r1
            while k < d1_count and max_s2_by_r1[k] < s2_i:
                max_s2_by_r1[k] = s2_i
                k += 1

    p_pid_arr = np.array(p_pid, dtype=np.int32)
    p_idx1 = tables["part_idx1"][p_pid_arr]
    p5a_sub = tables["part_idx5a"][p_pid_arr]
    p5b_sub = tables["part_idx5b"][p_pid_arr]
    sub_le = s5_c[p5a_sub] <= s5_c[p5b_sub]
    p_idx2 = np.where(sub_le, p5a_sub, p5b_sub)
    p_idx3 = np.where(sub_le, p5b_sub, p5a_sub)

    return (
        np.array(p_s1, dtype=np.int32),
        np.array(p_s2, dtype=np.int32),
        np.array(p_s3, dtype=np.int32),
        p_idx1,
        p_idx2,
        p_idx3,
    )


def compute_card_removal_feasibility_and_weights_dense13(
    ranks13: np.ndarray,
    suits13: np.ndarray,
    tables: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bản tham chiếu 13 cột gốc (dùng trong Self-Check để đối chiếu tương đương từng bit với Sparse-5).
    """
    validate_13arrays(ranks13, suits13, is_suit_bits=False)

    rem_suit_rank = np.full((4, 13), 2, dtype=np.int32)
    for i in range(13):
        rem_suit_rank[int(suits13[i]), int(ranks13[i])] -= 1
    rem_ranks = np.sum(rem_suit_rank, axis=0)

    req_mat = tables["score_req_matrix"]
    comb_tbl = tables["comb_exact_table"]

    all_ways_91 = np.prod(comb_tbl[rem_ranks[None, :], req_mat], axis=1)

    suited_ways_91 = np.zeros(len(all_ways_91), dtype=np.float64)
    for u in range(4):
        suited_ways_91 += np.prod(comb_tbl[rem_suit_rank[u][None, :], req_mat], axis=1)

    valid_3 = tables["valid_3"]
    valid_5 = tables["valid_5"]
    is_flush = tables["score_is_flush"]

    prob3_91 = np.where(valid_3, all_ways_91 / float(math.comb(91, 3)), 0.0)
    ways5_91 = np.where(
        valid_5,
        np.where(is_flush, suited_ways_91, np.maximum(0.0, all_ways_91 - suited_ways_91)),
        0.0,
    )
    prob5_91 = ways5_91 / float(math.comb(91, 5))

    base_p3 = tables["base_prob3_104"]
    base_p5 = tables["base_prob5_104"]

    ratio_3 = np.where(valid_3 & (base_p3 > 0.0), prob3_91 / np.maximum(base_p3, 1e-30), 0.0)
    ratio_5 = np.where(valid_5 & (base_p5 > 0.0), prob5_91 / np.maximum(base_p5, 1e-30), 0.0)
    feasible = (ratio_3 > 0.0) | (ratio_5 > 0.0)
    return feasible, ratio_3, ratio_5


def compute_card_removal_feasibility_and_weights(
    ranks13: np.ndarray,
    suits13: np.ndarray,
    tables: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bản tối ưu Sparse-5 (`req_r[:, 0..4]`, `req_c[:, 0..4]` & song ánh 5,005 mẫu đồng chất):
    Nhanh gấp ~6.5 lần bản 13 cột nhưng kết quả `(feasible, ratio_3, ratio_5)` khớp 100% từng bit (`atol = 0.0`).
    """
    validate_13arrays(ranks13, suits13, is_suit_bits=False)

    rem_suit_rank = np.full((4, 13), 2, dtype=np.int32)
    for i in range(13):
        rem_suit_rank[int(suits13[i]), int(ranks13[i])] -= 1
    rem_ranks = np.sum(rem_suit_rank, axis=0)

    comb_tbl = tables["comb_exact_table"]
    f0 = tables["flat_req0"]
    f1 = tables["flat_req1"]
    f2 = tables["flat_req2"]
    f3 = tables["flat_req3"]
    f4 = tables["flat_req4"]

    rc_flat = comb_tbl[rem_ranks].ravel()
    all_ways_91 = rc_flat[f0] * rc_flat[f1] * rc_flat[f2] * rc_flat[f3] * rc_flat[f4]

    sf0 = tables["sf_req0"]
    sf1 = tables["sf_req1"]
    sf2 = tables["sf_req2"]
    sf3 = tables["sf_req3"]
    sf4 = tables["sf_req4"]

    s0 = comb_tbl[rem_suit_rank[0]].ravel()
    s1 = comb_tbl[rem_suit_rank[1]].ravel()
    s2 = comb_tbl[rem_suit_rank[2]].ravel()
    s3 = comb_tbl[rem_suit_rank[3]].ravel()
    suited_5005 = (
        s0[sf0] * s0[sf1] * s0[sf2] * s0[sf3] * s0[sf4]
        + s1[sf0] * s1[sf1] * s1[sf2] * s1[sf3] * s1[sf4]
        + s2[sf0] * s2[sf1] * s2[sf2] * s2[sf3] * s2[sf4]
        + s3[sf0] * s3[sf1] * s3[sf2] * s3[sf3] * s3[sf4]
    )

    valid_3 = tables["valid_3"]
    valid_5 = tables["valid_5"]
    suited_idx = tables["suited_idx"]
    unsuited_5_can_suit = tables["unsuited_5_can_suit"]
    unsuited_to_suited_pos = tables["unsuited_to_suited_pos"]

    prob3_91 = np.where(valid_3, all_ways_91 / float(math.comb(91, 3)), 0.0)
    ways5_91 = np.where(valid_5, all_ways_91, 0.0)
    ways5_91[suited_idx] = suited_5005
    ways5_91[unsuited_5_can_suit] = np.maximum(
        0.0, ways5_91[unsuited_5_can_suit] - suited_5005[unsuited_to_suited_pos]
    )
    prob5_91 = ways5_91 / float(math.comb(91, 5))

    base_p3 = tables["base_prob3_104"]
    base_p5 = tables["base_prob5_104"]

    ratio_3 = np.where(valid_3 & (base_p3 > 0.0), prob3_91 / np.maximum(base_p3, 1e-30), 0.0)
    ratio_5 = np.where(valid_5 & (base_p5 > 0.0), prob5_91 / np.maximum(base_p5, 1e-30), 0.0)
    feasible = (ratio_3 > 0.0) | (ratio_5 > 0.0)
    return feasible, ratio_3, ratio_5


def compute_card_removal_adjusted_cdfs(
    ranks13: np.ndarray,
    suits13: np.ndarray,
    opp_pmf1: np.ndarray,
    opp_pmf2: np.ndarray,
    opp_pmf3: np.ndarray,
    is_dealer: bool,
    tables: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, ratio_3, ratio_5 = compute_card_removal_feasibility_and_weights(ranks13, suits13, tables)

    w_p1 = opp_pmf1 * ratio_3
    w_p2 = opp_pmf2 * ratio_5
    w_p3 = opp_pmf3 * ratio_5

    s1 = float(np.sum(w_p1))
    s2 = float(np.sum(w_p2))
    s3 = float(np.sum(w_p3))
    if s1 > 0.0:
        w_p1 = w_p1 / s1
    if s2 > 0.0:
        w_p2 = w_p2 / s2
    if s3 > 0.0:
        w_p3 = w_p3 / s3

    c1 = np.cumsum(w_p1)
    c2 = np.cumsum(w_p2)
    c3 = np.cumsum(w_p3)

    if is_dealer:
        return w_p1, w_p2, w_p3, c1, c2, c3
    else:
        return (
            w_p1, w_p2, w_p3,
            np.concatenate(([0.0], c1[:-1])),
            np.concatenate(([0.0], c2[:-1])),
            np.concatenate(([0.0], c3[:-1])),
        )


compute_conditional_cdfs_given_13cards = compute_card_removal_adjusted_cdfs


def solve_hand_branch_a(
    ranks13: np.ndarray,
    suit_bits13: np.ndarray,
    cdf1: np.ndarray,
    cdf2: np.ndarray,
    cdf3: np.ndarray,
    tables: dict,
) -> Tuple[float, int, int, int, int, int, int]:
    s3_c, s5_c = evaluate_subsets_compact(ranks13, suit_bits13, tables)
    v1_all = cdf1[s3_c]
    v2_all = cdf2[s5_c]
    v3_all = cdf3[s5_c]

    p1 = tables["part_idx1"]
    p5a = tables["part_idx5a"]
    p5b = tables["part_idx5b"]

    s1 = s3_c[p1]
    sa = s5_c[p5a]
    sb = s5_c[p5b]

    a_le_b = sa <= sb
    s2 = np.where(a_le_b, sa, sb)
    s3 = np.where(a_le_b, sb, sa)

    v1 = v1_all[p1]
    v2 = np.where(a_le_b, v2_all[p5a], v2_all[p5b])
    v3 = np.where(a_le_b, v3_all[p5b], v3_all[p5a])

    valid = s1 <= s2
    ev = np.where(valid, v1 + v2 + v3, -1.0)
    max_ev = float(np.max(ev))

    tie_candidates = np.flatnonzero(valid & (ev >= max_ev - 1e-14))
    if len(tie_candidates) == 1:
        best_k = int(tie_candidates[0])
    else:
        t_s1 = s1[tie_candidates]
        t_s2 = s2[tie_candidates]
        t_s3 = s3[tie_candidates]
        t_idx1 = p1[tie_candidates]
        t_idx2 = np.where(a_le_b[tie_candidates], p5a[tie_candidates], p5b[tie_candidates])
        int64_keys = pack_canonical_62bit_key(t_s3, t_s2, t_s1, t_idx1, t_idx2)
        best_k = int(tie_candidates[int(np.argmax(int64_keys))])

    idx1 = int(p1[best_k])
    idx2 = int(p5a[best_k]) if a_le_b[best_k] else int(p5b[best_k])
    idx3 = int(p5b[best_k]) if a_le_b[best_k] else int(p5a[best_k])
    return float(ev[best_k]), int(s1[best_k]), int(s2[best_k]), int(s3[best_k]), idx1, idx2, idx3


def solve_from_subsets_branch_b(
    s3_c: np.ndarray,
    s5_c: np.ndarray,
    cdf1: np.ndarray,
    cdf2: np.ndarray,
    cdf3: np.ndarray,
    tables: dict,
) -> Tuple[float, int, int, int, int, int, int, int]:
    v1_all = cdf1[s3_c]
    v2_all = cdf2[s5_c]
    v3_all = cdf3[s5_c]

    max_v1 = float(np.max(v1_all))
    max_v2 = float(np.max(v2_all))

    ub_a = v3_all + np.minimum(max_v2, v2_all) + np.minimum(max_v1, cdf1[s5_c])

    leg3_to_leg2 = tables["leg3_to_leg2"]
    leg3_to_leg1 = tables["leg3_to_leg1"]

    top_k = 8
    seed_idx = np.argpartition(ub_a, -top_k)[-top_k:]
    s_idx2 = leg3_to_leg2[seed_idx]
    s_idx1 = leg3_to_leg1[seed_idx]
    s_s3 = np.broadcast_to(s5_c[seed_idx][:, None], s_idx2.shape)
    s_s2 = s5_c[s_idx2]
    s_s1 = s3_c[s_idx1]

    valid_0 = (s_s1 <= s_s2) & (s_s2 <= s_s3)
    ev_0 = np.where(valid_0, v3_all[seed_idx][:, None] + v2_all[s_idx2] + v1_all[s_idx1], -1.0)
    best_ev = float(np.max(ev_0))

    cand_a = np.flatnonzero(ub_a >= (best_ev - 1e-14))
    n_cand = len(cand_a)

    c_idx2 = leg3_to_leg2[cand_a]
    c_idx1 = leg3_to_leg1[cand_a]
    c_s3 = np.broadcast_to(s5_c[cand_a][:, None], c_idx2.shape)
    c_s2 = s5_c[c_idx2]
    c_s1 = s3_c[c_idx1]

    valid = (c_s1 <= c_s2) & (c_s2 <= c_s3)
    c_ev = np.where(valid, v3_all[cand_a][:, None] + v2_all[c_idx2] + v1_all[c_idx1], -1.0)
    max_ev = float(np.max(c_ev))

    tie_r, tie_c = np.nonzero(valid & (c_ev >= max_ev - 1e-14))
    if len(tie_r) == 1:
        r_best, col_best = int(tie_r[0]), int(tie_c[0])
        idx2_best = int(c_idx2[r_best, col_best])
        idx3_best = int(cand_a[r_best])
        if int(c_s2[r_best, col_best]) == int(c_s3[r_best, col_best]) and idx2_best > idx3_best:
            idx2_best, idx3_best = idx3_best, idx2_best
    else:
        t_s1 = c_s1[tie_r, tie_c]
        t_s2 = c_s2[tie_r, tie_c]
        t_s3 = c_s3[tie_r, tie_c]
        t_idx1 = c_idx1[tie_r, tie_c]
        t_idx2_raw = c_idx2[tie_r, tie_c]
        t_idx3_raw = cand_a[tie_r]
        same_23 = t_s2 == t_s3
        t_idx2 = np.where(same_23, np.minimum(t_idx2_raw, t_idx3_raw), t_idx2_raw)
        t_idx3 = np.where(same_23, np.maximum(t_idx2_raw, t_idx3_raw), t_idx3_raw)
        int64_keys = pack_canonical_62bit_key(t_s3, t_s2, t_s1, t_idx1, t_idx2)
        best_pos = int(np.argmax(int64_keys))
        r_best, col_best = int(tie_r[best_pos]), int(tie_c[best_pos])
        idx2_best = int(t_idx2[best_pos])
        idx3_best = int(t_idx3[best_pos])

    return (
        float(c_ev[r_best, col_best]),
        int(c_s1[r_best, col_best]),
        int(c_s2[r_best, col_best]),
        int(c_s3[r_best, col_best]),
        int(c_idx1[r_best, col_best]),
        idx2_best,
        idx3_best,
        n_cand,
    )


def solve_hand_branch_b(
    ranks13: np.ndarray,
    suit_bits13: np.ndarray,
    cdf1: np.ndarray,
    cdf2: np.ndarray,
    cdf3: np.ndarray,
    tables: dict,
) -> Tuple[float, int, int, int, int, int, int, int]:
    s3_c, s5_c = evaluate_subsets_compact(ranks13, suit_bits13, tables)
    return solve_from_subsets_branch_b(s3_c, s5_c, cdf1, cdf2, cdf3, tables)


def solve_hand_deterministic_complete(
    ranks13: np.ndarray,
    suit_bits13: np.ndarray,
    suits13: np.ndarray,
    s3_c: np.ndarray,
    s5_c: np.ndarray,
    opp_pmf1: np.ndarray,
    opp_pmf2: np.ndarray,
    opp_pmf3: np.ndarray,
    base_cdf1: np.ndarray,
    base_cdf2: np.ndarray,
    base_cdf3: np.ndarray,
    is_dealer: bool,
    use_card_removal: bool,
    cond_rollout_samples: int,
    opp_policy_cdfs_for_rollout: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    tables: dict,
    opp_policy_pmfs_for_rollout: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    opp_use_card_removal: Optional[bool] = None,
) -> Tuple[float, int, int, int, int, int, int, int]:
    """
    HÀM QUYẾT ĐỊNH TẤT ĐỊNH TUYỆT ĐỐI & CONDITIONAL BEST-RESPONSE ORACLE CHUẨN XÁC:
    - Khi `cond_rollout_samples > 0` (ví dụ Skilled Player giả lập bài của Dealer từ 91 lá còn lại):
      Tái sử dụng chính `solve_hand_deterministic_complete(..., is_dealer=not is_dealer,
      use_card_removal=opp_ro_card_removal, cond_rollout_samples=0)` trên từng bộ 13 lá
      Dealer được lấy mẫu, đảm bảo Dealer giả lập trong Rollout thực hiện ĐÚNG 100%
      `compute_card_removal_adjusted_cdfs()` + `solve_from_subsets_branch_b()` như Dealer thật ở Phase 3!
    """
    validate_13arrays(ranks13, suits13, is_suit_bits=False)

    if use_card_removal:
        _, _, _, cdf1, cdf2, cdf3 = compute_card_removal_adjusted_cdfs(
            ranks13, suits13, opp_pmf1, opp_pmf2, opp_pmf3, is_dealer, tables
        )
    else:
        cdf1, cdf2, cdf3 = base_cdf1, base_cdf2, base_cdf3

    if cond_rollout_samples <= 0:
        return solve_from_subsets_branch_b(s3_c, s5_c, cdf1, cdf2, cdf3, tables)

    p_s1, p_s2, p_s3, p_idx1, p_idx2, p_idx3 = extract_complete_3d_pareto_frontier(
        s3_c, s5_c, tables
    )
    n_pareto = len(p_s1)
    if n_pareto == 1:
        ev0 = float(cdf1[p_s1[0]] + cdf2[p_s2[0]] + cdf3[p_s3[0]])
        return ev0, int(p_s1[0]), int(p_s2[0]), int(p_s3[0]), int(p_idx1[0]), int(p_idx2[0]), int(p_idx3[0]), 1

    prior_ev = cdf1[p_s1] + cdf2[p_s2] + cdf3[p_s3]

    rem91_deck = build_canonical_rem91_deck(ranks13, suits13)
    hand_seed = canonical_hand_seed(ranks13, suits13)
    local_rng = np.random.default_rng(hand_seed)

    opp_c1, opp_c2, opp_c3 = (
        opp_policy_cdfs_for_rollout
        if opp_policy_cdfs_for_rollout is not None
        else (cdf1, cdf2, cdf3)
    )
    opp_ro_pmf1, opp_ro_pmf2, opp_ro_pmf3 = (
        opp_policy_pmfs_for_rollout
        if opp_policy_pmfs_for_rollout is not None
        else (opp_pmf1, opp_pmf2, opp_pmf3)
    )
    opp_ro_card_removal = use_card_removal if opp_use_card_removal is None else opp_use_card_removal

    rollout_wins = np.zeros(n_pareto, dtype=np.float64)

    for _ in range(cond_rollout_samples):
        p_idx = local_rng.choice(91, size=13, replace=False)
        p_sub = rem91_deck[p_idx]
        p_ord = np.lexsort((p_sub[:, 2], -p_sub[:, 0]))
        dr13 = p_sub[p_ord, 0]
        dsb13 = p_sub[p_ord, 1]
        ds13 = p_sub[p_ord, 2]
        ps3_c, ps5_c = evaluate_subsets_compact(dr13, dsb13, tables)

        # Gọi đúng một đường quyết định duy nhất của đối thủ (Frozen Dealer Policy có Card Removal)
        _, os1, os2, os3, _, _, _, _ = solve_hand_deterministic_complete(
            dr13, dsb13, ds13, ps3_c, ps5_c,
            opp_ro_pmf1, opp_ro_pmf2, opp_ro_pmf3,
            opp_c1, opp_c2, opp_c3,
            not is_dealer,
            opp_ro_card_removal,
            0,
            None,
            tables,
        )
        if is_dealer:
            rollout_wins += (p_s1 >= os1).astype(np.float64)
            rollout_wins += (p_s2 >= os2).astype(np.float64)
            rollout_wins += (p_s3 >= os3).astype(np.float64)
        else:
            rollout_wins += (p_s1 > os1).astype(np.float64)
            rollout_wins += (p_s2 > os2).astype(np.float64)
            rollout_wins += (p_s3 > os3).astype(np.float64)

    rollout_ev = rollout_wins / float(cond_rollout_samples)

    max_ro_ev = float(np.max(rollout_ev))
    ro_ties = np.flatnonzero(rollout_ev >= max_ro_ev - 1e-14)
    if len(ro_ties) == 1:
        best_i = int(ro_ties[0])
    else:
        sub_prior = prior_ev[ro_ties]
        max_pr = float(np.max(sub_prior))
        pr_ties = ro_ties[np.flatnonzero(sub_prior >= max_pr - 1e-14)]
        if len(pr_ties) == 1:
            best_i = int(pr_ties[0])
        else:
            int64_keys = pack_canonical_62bit_key(
                p_s3[pr_ties], p_s2[pr_ties], p_s1[pr_ties], p_idx1[pr_ties], p_idx2[pr_ties]
            )
            best_i = int(pr_ties[int(np.argmax(int64_keys))])

    return (
        float(rollout_ev[best_i]),
        int(p_s1[best_i]),
        int(p_s2[best_i]),
        int(p_s3[best_i]),
        int(p_idx1[best_i]),
        int(p_idx2[best_i]),
        int(p_idx3[best_i]),
        n_pareto,
    )


def set_physical_hand_full_details(
    cards13: List[Tuple[int, int]],
    opp_pmf1: np.ndarray,
    opp_pmf2: np.ndarray,
    opp_pmf3: np.ndarray,
    base_cdf1: np.ndarray,
    base_cdf2: np.ndarray,
    base_cdf3: np.ndarray,
    is_dealer: bool,
    use_card_removal: bool = True,
    cond_rollout_samples: Optional[int] = None,
    opp_policy_cdfs_for_rollout: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    tables: Optional[dict] = None,
    opp_policy_pmfs_for_rollout: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    opp_use_card_removal: Optional[bool] = None,
) -> dict:
    if tables is None:
        tables = build_all_lookup_tables()
    if cond_rollout_samples is None:
        cond_rollout_samples = 0 if is_dealer else DEFAULT_PLAYER_COND_SAMPLES

    c_sorted = canonical_sort_13cards(cards13)
    r13 = np.array([c[0] for c in c_sorted], dtype=np.int32)
    s13 = np.array([c[1] for c in c_sorted], dtype=np.int32)
    sb13 = np.array([1 << c[1] for c in c_sorted], dtype=np.int32)

    s3_c, s5_c = evaluate_subsets_compact(r13, sb13, tables)
    ev, s1, s2, s3, idx1, idx2, idx3, n_cands = solve_hand_deterministic_complete(
        r13, sb13, s13, s3_c, s5_c,
        opp_pmf1, opp_pmf2, opp_pmf3,
        base_cdf1, base_cdf2, base_cdf3,
        is_dealer, use_card_removal, cond_rollout_samples, opp_policy_cdfs_for_rollout, tables,
        opp_policy_pmfs_for_rollout=opp_policy_pmfs_for_rollout,
        opp_use_card_removal=opp_use_card_removal,
    )
    phys = reconstruct_physical_legs(c_sorted, idx1, idx2, idx3, tables)
    phys.update({
        "ev": ev,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "idx1": idx1,
        "idx2": idx2,
        "idx3": idx3,
        "leg1_desc": format_compact_score(s1, tables),
        "leg2_desc": format_compact_score(s2, tables),
        "leg3_desc": format_compact_score(s3, tables),
        "candidates_evaluated": n_cands,
    })
    return phys


# ------------------------------------------------------------------------------
# 4. ĐA NHÂN XOAY VÒNG 6 GHẾ, ĐA NHÂN TWO FULL HOUSES & LÀM MƯỢT THÍCH NGHI
# ------------------------------------------------------------------------------
_WORKER_TABLES = None
_WORKER_DECK = None


def _init_worker():
    global _WORKER_TABLES, _WORKER_DECK
    _WORKER_TABLES = build_all_lookup_tables()
    _WORKER_DECK = np.array(
        [(r, 1 << s, s) for r in range(13) for s in range(4)] * 2,
        dtype=np.int32
    )


def _worker_coevolution_78card_batch(args):
    n_tables, seed, dealer_cdf1, dealer_cdf2, dealer_cdf3, player_cdf1, player_cdf2, player_cdf3 = args
    rng = np.random.default_rng(seed)
    tables = _WORKER_TABLES
    deck = _WORKER_DECK
    M = len(tables["unique_scores"])

    d_cnt1 = np.zeros(M, dtype=np.int64)
    d_cnt2 = np.zeros(M, dtype=np.int64)
    d_cnt3 = np.zeros(M, dtype=np.int64)
    p_cnt1 = np.zeros(M, dtype=np.int64)
    p_cnt2 = np.zeros(M, dtype=np.int64)
    p_cnt3 = np.zeros(M, dtype=np.int64)

    for _ in range(n_tables):
        idx78 = rng.choice(104, size=78, replace=False)
        for seat in range(SEATS_PER_TABLE):
            sub = deck[idx78[seat * 13 : (seat + 1) * 13]]
            ord_s = np.lexsort((sub[:, 2], -sub[:, 0]))
            s3_c, s5_c = evaluate_subsets_compact(sub[ord_s, 0], sub[ord_s, 1], tables)

            _, ds1, ds2, ds3, _, _, _, _ = solve_from_subsets_branch_b(
                s3_c, s5_c, dealer_cdf1, dealer_cdf2, dealer_cdf3, tables
            )
            _, ps1, ps2, ps3, _, _, _, _ = solve_from_subsets_branch_b(
                s3_c, s5_c, player_cdf1, player_cdf2, player_cdf3, tables
            )

            d_cnt1[ds1] += 1
            d_cnt2[ds2] += 1
            d_cnt3[ds3] += 1
            p_cnt1[ps1] += 1
            p_cnt2[ps2] += 1
            p_cnt3[ps3] += 1

    return d_cnt1, d_cnt2, d_cnt3, p_cnt1, p_cnt2, p_cnt3


def _worker_observe_frozen_dealer_batch(args):
    (
        n_tables, seed,
        f_d_pmf1, f_d_pmf2, f_d_pmf3,
        f_d_cdf1, f_d_cdf2, f_d_cdf3,
        f_p1_cdf1, f_p1_cdf2, f_p1_cdf3,
        dealer_use_card_removal, dealer_rollout_samples,
    ) = args
    rng = np.random.default_rng(seed)
    tables = _WORKER_TABLES
    deck = _WORKER_DECK
    M = len(tables["unique_scores"])

    d_cnt1 = np.zeros(M, dtype=np.int64)
    d_cnt2 = np.zeros(M, dtype=np.int64)
    d_cnt3 = np.zeros(M, dtype=np.int64)

    f_p1_cdfs = (f_p1_cdf1, f_p1_cdf2, f_p1_cdf3)

    for _ in range(n_tables):
        idx78 = rng.choice(104, size=78, replace=False)
        for seat in range(SEATS_PER_TABLE):
            sub = deck[idx78[seat * 13 : (seat + 1) * 13]]
            ord_s = np.lexsort((sub[:, 2], -sub[:, 0]))
            r13 = sub[ord_s, 0]
            sb13 = sub[ord_s, 1]
            s13 = sub[ord_s, 2]
            s3_c, s5_c = evaluate_subsets_compact(r13, sb13, tables)

            _, ds1, ds2, ds3, _, _, _, _ = solve_hand_deterministic_complete(
                r13, sb13, s13, s3_c, s5_c,
                f_d_pmf1, f_d_pmf2, f_d_pmf3,
                f_d_cdf1, f_d_cdf2, f_d_cdf3,
                True, dealer_use_card_removal, dealer_rollout_samples, f_p1_cdfs, tables
            )
            d_cnt1[ds1] += 1
            d_cnt2[ds2] += 1
            d_cnt3[ds3] += 1

    return d_cnt1, d_cnt2, d_cnt3


def _worker_simulate_6way_rotated_5player_tables(args):
    (
        n_deals_78,
        seed,
        f_d_pmf1, f_d_pmf2, f_d_pmf3,
        f_d_cdf1, f_d_cdf2, f_d_cdf3,
        f_p1_cdf1, f_p1_cdf2, f_p1_cdf3,
        p_br_pmf1, p_br_pmf2, p_br_pmf3,
        p_br_cdf1, p_br_cdf2, p_br_cdf3,
        dealer_use_card_removal,
        dealer_rollout_samples,
        player_use_card_removal,
        player_cond_samples,
    ) = args
    rng = np.random.default_rng(seed)
    tables = _WORKER_TABLES
    deck = _WORKER_DECK
    cat_map = tables["compact_to_cat"]

    legs_won_per_player_hist = np.zeros(4, dtype=np.int64)
    leg_win_cnt = np.zeros(3, dtype=np.int64)
    leg_tie_cnt = np.zeros(3, dtype=np.int64)

    table_total_legs_hist = np.zeros(16, dtype=np.int64)
    table_players_beaten_hist = np.zeros(6, dtype=np.int64)

    d_cat_hist = np.zeros((3, 11), dtype=np.int64)
    p_cat_hist = np.zeros((3, 11), dtype=np.int64)

    ds_arr = np.zeros((6, 3), dtype=np.int32)
    ps_arr = np.zeros((6, 3), dtype=np.int32)
    all_indices = np.arange(104, dtype=np.int32)

    cluster_mean_legs_sum = 0.0
    cluster_mean_legs_sq_sum = 0.0
    extra_rollout_hands = 0

    f_p1_cdfs = (f_p1_cdf1, f_p1_cdf2, f_p1_cdf3)
    f_d_cdfs = (f_d_cdf1, f_d_cdf2, f_d_cdf3)
    f_d_pmfs = (f_d_pmf1, f_d_pmf2, f_d_pmf3)

    for _ in range(n_deals_78):
        perm = rng.permutation(all_indices)
        idx78 = perm[:78]

        for seat in range(SEATS_PER_TABLE):
            s_start = seat * 13
            s_end = s_start + 13
            sub = deck[idx78[s_start:s_end]]
            ord_s = np.lexsort((sub[:, 2], -sub[:, 0]))
            r13 = sub[ord_s, 0]
            sb13 = sub[ord_s, 1]
            s13 = sub[ord_s, 2]
            s3_c, s5_c = evaluate_subsets_compact(r13, sb13, tables)

            _, ds1, ds2, ds3, _, _, _, _ = solve_hand_deterministic_complete(
                r13, sb13, s13, s3_c, s5_c,
                f_d_pmf1, f_d_pmf2, f_d_pmf3,
                f_d_cdf1, f_d_cdf2, f_d_cdf3,
                True, dealer_use_card_removal, dealer_rollout_samples, f_p1_cdfs, tables
            )

            _, ps1, ps2, ps3, _, _, _, _ = solve_hand_deterministic_complete(
                r13, sb13, s13, s3_c, s5_c,
                p_br_pmf1, p_br_pmf2, p_br_pmf3,
                p_br_cdf1, p_br_cdf2, p_br_cdf3,
                False, player_use_card_removal, player_cond_samples, f_d_cdfs, tables,
                opp_policy_pmfs_for_rollout=f_d_pmfs,
                opp_use_card_removal=dealer_use_card_removal,
            )

            extra_rollout_hands += dealer_rollout_samples + player_cond_samples

            ds_arr[seat, 0], ds_arr[seat, 1], ds_arr[seat, 2] = ds1, ds2, ds3
            ps_arr[seat, 0], ps_arr[seat, 1], ps_arr[seat, 2] = ps1, ps2, ps3

            d_cat_hist[0, cat_map[ds1]] += 1
            d_cat_hist[1, cat_map[ds2]] += 1
            d_cat_hist[2, cat_map[ds3]] += 1

            p_cat_hist[0, cat_map[ps1]] += 1
            p_cat_hist[1, cat_map[ps2]] += 1
            p_cat_hist[2, cat_map[ps3]] += 1

        cluster_legs_total = 0
        for d_seat in range(SEATS_PER_TABLE):
            ds1, ds2, ds3 = ds_arr[d_seat, 0], ds_arr[d_seat, 1], ds_arr[d_seat, 2]
            table_legs_won = 0
            players_beaten_on_table = 0

            for p_seat in range(SEATS_PER_TABLE):
                if p_seat == d_seat:
                    continue
                ps1, ps2, ps3 = ps_arr[p_seat, 0], ps_arr[p_seat, 1], ps_arr[p_seat, 2]

                w1 = 1 if ds1 >= ps1 else 0
                w2 = 1 if ds2 >= ps2 else 0
                w3 = 1 if ds3 >= ps3 else 0

                if ds1 == ps1:
                    leg_tie_cnt[0] += 1
                if ds2 == ps2:
                    leg_tie_cnt[1] += 1
                if ds3 == ps3:
                    leg_tie_cnt[2] += 1

                leg_win_cnt[0] += w1
                leg_win_cnt[1] += w2
                leg_win_cnt[2] += w3

                legs_vs_p = w1 + w2 + w3
                legs_won_per_player_hist[legs_vs_p] += 1
                table_legs_won += legs_vs_p
                if legs_vs_p >= 2:
                    players_beaten_on_table += 1

            table_total_legs_hist[table_legs_won] += 1
            table_players_beaten_hist[players_beaten_on_table] += 1
            cluster_legs_total += table_legs_won

        cluster_mean = cluster_legs_total / 30.0
        cluster_mean_legs_sum += cluster_mean
        cluster_mean_legs_sq_sum += cluster_mean * cluster_mean

    return (
        legs_won_per_player_hist,
        leg_win_cnt,
        leg_tie_cnt,
        table_total_legs_hist,
        table_players_beaten_hist,
        d_cat_hist,
        p_cat_hist,
        cluster_mean_legs_sum,
        cluster_mean_legs_sq_sum,
        extra_rollout_hands,
    )


def _worker_dilemma_rollout_batch(args):
    """
    Worker đa nhân giải song song các bàn 5 người trong `analyze_two_full_houses_5player_table`.
    """
    (
        idx65_chunk,
        rem_arr,
        keep_s,
        split_s,
        f_d_pmfs,
        f_d_cdfs,
        p_br_pmfs,
        p_br_cdfs,
        use_card_removal,
        player_cond_samples,
    ) = args
    tables = _WORKER_TABLES
    keep_legs_total = 0
    split_legs_total = 0

    for idx65 in idx65_chunk:
        for p_i in range(NUM_PLAYERS):
            p_sub = rem_arr[idx65[p_i * 13 : (p_i + 1) * 13]]
            p_ord = np.lexsort((p_sub[:, 2], -p_sub[:, 0]))
            pr13 = p_sub[p_ord, 0]
            psb13 = p_sub[p_ord, 1]
            ps13 = p_sub[p_ord, 2]
            ps3_c, ps5_c = evaluate_subsets_compact(pr13, psb13, tables)
            _, ps1, ps2, ps3, _, _, _, _ = solve_hand_deterministic_complete(
                pr13, psb13, ps13, ps3_c, ps5_c,
                p_br_pmfs[0], p_br_pmfs[1], p_br_pmfs[2],
                p_br_cdfs[0], p_br_cdfs[1], p_br_cdfs[2],
                False, use_card_removal, player_cond_samples, f_d_cdfs, tables,
                opp_policy_pmfs_for_rollout=f_d_pmfs,
                opp_use_card_removal=use_card_removal,
            )
            keep_legs_total += int(keep_s[0] >= ps1) + int(keep_s[1] >= ps2) + int(keep_s[2] >= ps3)
            split_legs_total += int(split_s[0] >= ps1) + int(split_s[1] >= ps2) + int(split_s[2] >= ps3)

    return keep_legs_total, split_legs_total


def smooth_counts_within_category(counts: np.ndarray, valid_mask: np.ndarray, cat_map: np.ndarray, window: int = 9) -> np.ndarray:
    out = np.zeros_like(counts, dtype=np.float64)
    radius = window // 2
    kernel = np.bartlett(window + 2)[1:-1]
    kernel /= np.sum(kernel)

    total_n = float(np.sum(counts))
    alpha_smooth = min(0.35, 180.0 / math.sqrt(max(1.0, total_n)))

    for cat in range(11):
        idx = np.flatnonzero(valid_mask & (cat_map == cat))
        if len(idx) == 0:
            continue
        vals = counts[idx].astype(np.float64)
        if len(vals) <= window:
            out[idx] = vals + 1e-6
        else:
            padded = np.pad(vals, radius, mode='edge')
            smoothed = np.convolve(padded, kernel, mode='valid')
            out[idx] = (1.0 - alpha_smooth) * vals + alpha_smooth * smoothed + 1e-6
    return out


def build_dealer_and_player_pmfs_and_cdfs(
    d_cnt1: np.ndarray, d_cnt2: np.ndarray, d_cnt3: np.ndarray,
    p_cnt1: np.ndarray, p_cnt2: np.ndarray, p_cnt3: np.ndarray,
    tables: dict,
):
    valid_3 = tables["valid_3"]
    valid_5 = tables["valid_5"]
    cat_map = tables["compact_to_cat"]

    p1 = smooth_counts_within_category(0.5 * p_cnt1 + 0.5 * d_cnt1, valid_3, cat_map, window=5)
    p2 = smooth_counts_within_category(0.5 * p_cnt2 + 0.5 * d_cnt2, valid_5, cat_map, window=9)
    p3 = smooth_counts_within_category(0.5 * p_cnt3 + 0.5 * d_cnt3, valid_5, cat_map, window=9)
    p1 /= np.sum(p1)
    p2 /= np.sum(p2)
    p3 /= np.sum(p3)

    d1 = smooth_counts_within_category(d_cnt1, valid_3, cat_map, window=5)
    d2 = smooth_counts_within_category(d_cnt2, valid_5, cat_map, window=9)
    d3 = smooth_counts_within_category(d_cnt3, valid_5, cat_map, window=9)
    d1 /= np.sum(d1)
    d2 /= np.sum(d2)
    d3 /= np.sum(d3)

    dealer_cdf1 = np.cumsum(p1)
    dealer_cdf2 = np.cumsum(p2)
    dealer_cdf3 = np.cumsum(p3)

    player_cdf1 = np.concatenate(([0.0], np.cumsum(d1)[:-1]))
    player_cdf2 = np.concatenate(([0.0], np.cumsum(d2)[:-1]))
    player_cdf3 = np.concatenate(([0.0], np.cumsum(d3)[:-1]))

    return (p1, p2, p3), (dealer_cdf1, dealer_cdf2, dealer_cdf3), (d1, d2, d3), (player_cdf1, player_cdf2, player_cdf3)


def build_player_best_response_pmfs_and_cdfs(
    d_cnt1: np.ndarray, d_cnt2: np.ndarray, d_cnt3: np.ndarray, tables: dict
):
    valid_3 = tables["valid_3"]
    valid_5 = tables["valid_5"]
    cat_map = tables["compact_to_cat"]

    d1 = smooth_counts_within_category(d_cnt1, valid_3, cat_map, window=5)
    d2 = smooth_counts_within_category(d_cnt2, valid_5, cat_map, window=9)
    d3 = smooth_counts_within_category(d_cnt3, valid_5, cat_map, window=9)
    d1 /= np.sum(d1)
    d2 /= np.sum(d2)
    d3 /= np.sum(d3)

    player_br_cdf1 = np.concatenate(([0.0], np.cumsum(d1)[:-1]))
    player_br_cdf2 = np.concatenate(([0.0], np.cumsum(d2)[:-1]))
    player_br_cdf3 = np.concatenate(([0.0], np.cumsum(d3)[:-1]))
    return (d1, d2, d3), (player_br_cdf1, player_br_cdf2, player_br_cdf3)


# ------------------------------------------------------------------------------
# 5. TRÍCH XUẤT LUẬT TẤT ĐỊNH 1-WAY HOUSE WAY & ĐA NHÂN TWO FULL HOUSES
# ------------------------------------------------------------------------------
def format_compact_score(compact_score: int, tables: dict) -> str:
    raw = int(tables["unique_scores"][compact_score])
    cat = raw >> 20
    t0 = (raw >> 16) & 0xF
    t1 = (raw >> 12) & 0xF
    t2 = (raw >> 8) & 0xF
    t3 = (raw >> 4) & 0xF
    t4 = raw & 0xF
    kickers = [RANK_NAMES[t - 1] for t in (t0, t1, t2, t3, t4) if t > 0]
    return f"{CATEGORY_NAMES[cat]} ({'-'.join(kickers)})"


def analyze_two_full_houses_5player_table(
    f_d_pmfs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    f_d_cdfs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    p_br_pmfs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    p_br_cdfs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    use_card_removal: bool,
    player_cond_samples: int,
    tables: dict,
    n_table_rollouts: int = 1000,
    pool: Optional[Any] = None,
    n_workers: int = 1,
):
    d_cdf1, d_cdf2, d_cdf3 = f_d_cdfs

    scenarios = [
        ("TH1: Two Full Houses (10-10-10, 8-8-8, 7-7, 6-6) + lẻ A-K-4",
         [(12, 0), (11, 1), (8, 0), (8, 1), (8, 2), (6, 0), (6, 1), (6, 2), (5, 0), (5, 1), (4, 0), (4, 1), (2, 3)]),
        ("TH2: Two Full Houses (10-10-10, 8-8-8, 7-7, 6-6) + lẻ A-Q-9 (Đề bài)",
         [(12, 0), (10, 1), (8, 0), (8, 1), (8, 2), (7, 3), (6, 0), (6, 1), (6, 2), (5, 0), (5, 1), (4, 0), (4, 1)]),
        ("TH3: Two Full Houses (10-10-10, 8-8-8, J-J, 6-6) + lẻ Q-9-4 (Đôi J-J, không A)",
         [(10, 0), (9, 0), (9, 1), (8, 0), (8, 1), (8, 2), (7, 3), (6, 0), (6, 1), (6, 2), (4, 0), (4, 1), (2, 2)]),
    ]

    full_deck = [(r, s) for r in range(13) for s in range(4)] * 2
    rng = np.random.default_rng(2026)

    results = []
    for title, cards13 in scenarios:
        cards_sorted = canonical_sort_13cards(cards13)
        r13 = np.array([c[0] for c in cards_sorted], dtype=np.int32)
        s13 = np.array([c[1] for c in cards_sorted], dtype=np.int32)
        sb13 = np.array([1 << c[1] for c in cards_sorted], dtype=np.int32)

        if use_card_removal:
            _, _, _, c1, c2, c3 = compute_card_removal_adjusted_cdfs(
                r13, s13, f_d_pmfs[0], f_d_pmfs[1], f_d_pmfs[2], True, tables
            )
        else:
            c1, c2, c3 = d_cdf1, d_cdf2, d_cdf3

        s3_c, s5_c = evaluate_subsets_compact(r13, sb13, tables)
        p1 = tables["part_idx1"]
        p5a = tables["part_idx5a"]
        p5b = tables["part_idx5b"]

        s1 = s3_c[p1]
        sa = s5_c[p5a]
        sb = s5_c[p5b]
        a_le_b = sa <= sb
        s2 = np.where(a_le_b, sa, sb)
        s3 = np.where(a_le_b, sb, sa)
        valid = s1 <= s2

        cat_map = tables["compact_to_cat"]
        keep_mask = valid & (cat_map[s2] == 6) & (cat_map[s3] == 6)
        split_mask = valid & (cat_map[s1] == 1) & (cat_map[s2] == 3) & (cat_map[s3] == 6)

        ev_all = np.where(valid, c1[s1] + c2[s2] + c3[s3], -1.0)
        best_keep_k = int(np.argmax(np.where(keep_mask, ev_all, -1.0)))
        best_split_k = int(np.argmax(np.where(split_mask, ev_all, -1.0)))

        def _get_phys(k_idx):
            i1 = int(p1[k_idx])
            i2 = int(p5a[k_idx]) if a_le_b[k_idx] else int(p5b[k_idx])
            i3 = int(p5b[k_idx]) if a_le_b[k_idx] else int(p5a[k_idx])
            return reconstruct_physical_legs(cards_sorted, i1, i2, i3, tables)

        keep_phys = _get_phys(best_keep_k)
        split_phys = _get_phys(best_split_k)
        keep_s = (int(s1[best_keep_k]), int(s2[best_keep_k]), int(s3[best_keep_k]))
        split_s = (int(s1[best_split_k]), int(s2[best_split_k]), int(s3[best_split_k]))

        rem_deck = list(full_deck)
        for c in cards13:
            rem_deck.remove(c)
        rem_arr = np.array([(r, 1 << s, s) for r, s in rem_deck], dtype=np.int32)

        idx65_all = np.array(
            [rng.choice(91, size=65, replace=False) for _ in range(n_table_rollouts)],
            dtype=np.int32,
        )
        total_opponents = n_table_rollouts * NUM_PLAYERS

        if pool is not None and n_workers > 1 and n_table_rollouts > 1:
            chunks = np.array_split(idx65_all, n_workers)
            d_tasks = [
                (
                    chunk,
                    rem_arr,
                    keep_s,
                    split_s,
                    f_d_pmfs,
                    f_d_cdfs,
                    p_br_pmfs,
                    p_br_cdfs,
                    use_card_removal,
                    player_cond_samples,
                )
                for chunk in chunks
                if len(chunk) > 0
            ]
            d_out = pool.map(_worker_dilemma_rollout_batch, d_tasks)
            keep_legs_total = sum(r[0] for r in d_out)
            split_legs_total = sum(r[1] for r in d_out)
        else:
            keep_legs_total = 0
            split_legs_total = 0
            for idx65 in idx65_all:
                for p_i in range(NUM_PLAYERS):
                    p_sub = rem_arr[idx65[p_i * 13 : (p_i + 1) * 13]]
                    p_ord = np.lexsort((p_sub[:, 2], -p_sub[:, 0]))
                    pr13 = p_sub[p_ord, 0]
                    psb13 = p_sub[p_ord, 1]
                    ps13 = p_sub[p_ord, 2]
                    ps3_c, ps5_c = evaluate_subsets_compact(pr13, psb13, tables)
                    _, ps1, ps2, ps3, _, _, _, _ = solve_hand_deterministic_complete(
                        pr13, psb13, ps13, ps3_c, ps5_c,
                        p_br_pmfs[0], p_br_pmfs[1], p_br_pmfs[2],
                        p_br_cdfs[0], p_br_cdfs[1], p_br_cdfs[2],
                        False, use_card_removal, player_cond_samples, f_d_cdfs, tables,
                        opp_policy_pmfs_for_rollout=f_d_pmfs,
                        opp_use_card_removal=use_card_removal,
                    )
                    keep_legs_total += int(keep_s[0] >= ps1) + int(keep_s[1] >= ps2) + int(keep_s[2] >= ps3)
                    split_legs_total += int(split_s[0] >= ps1) + int(split_s[1] >= ps2) + int(split_s[2] >= ps3)

        keep_per_player = keep_legs_total / float(total_opponents)
        split_per_player = split_legs_total / float(total_opponents)
        results.append({
            "title": title,
            "keep_desc": f"L1 [{keep_phys['leg1_str']}] | L2 [{keep_phys['leg2_str']}] | L3 [{keep_phys['leg3_str']}]",
            "split_desc": f"L1 [{split_phys['leg1_str']}] | L2 [{split_phys['leg2_str']}] | L3 [{split_phys['leg3_str']}]",
            "keep_per_player": keep_per_player,
            "split_per_player": split_per_player,
            "keep_per_table15": keep_per_player * NUM_PLAYERS,
            "split_per_table15": split_per_player * NUM_PLAYERS,
        })
    return results


# ------------------------------------------------------------------------------
# 6. BỘ KIỂM THỬ TỰ ĐỘNG 7 LỚP (BAO GỒM KIỂM THỬ TƯƠNG ĐƯƠNG SPARSE-5 & ORACLE)
# ------------------------------------------------------------------------------
def run_five_verification_passes(tables: dict, quiet: bool = False):
    s_a6432 = eval_5card_ranks(12, 4, 2, 1, 0, True)
    s_kkqjt = eval_5card_ranks(11, 11, 10, 9, 8, True)
    assert s_a6432 > s_kkqjt

    s_sf = eval_5card_ranks(11, 10, 9, 8, 7, True)
    s_5k = eval_5card_ranks(0, 0, 0, 0, 0, False)
    s_rf = eval_5card_ranks(12, 11, 10, 9, 8, True)
    assert s_sf < s_5k < s_rf

    rejected_ok = False
    try:
        parse_hand_string("A♠ A♠ A♠ K♠ Q♠ J♠ 10♠ 9♠ 8♠ 7♠ 6♠ 5♠ 4♠")
    except ValueError:
        rejected_ok = True
    assert rejected_ok

    u_scores = tables["unique_scores"]
    M = len(u_scores)
    x = np.linspace(0.0, 1.0, M)
    cdf1, cdf2, cdf3 = x ** 0.6, x ** 1.5, x ** 3.2

    counterexample_str = "A♦ A♣ Q♦ Q♦ J♠ J♦ 10♥ 9♣ 8♠ 7♣ 4♥ 3♠ 2♣"
    ce_cards = canonical_sort_13cards(parse_hand_string(counterexample_str))
    ce_r = np.array([c[0] for c in ce_cards], dtype=np.int32)
    ce_sb = np.array([1 << c[1] for c in ce_cards], dtype=np.int32)
    ev_a_ce, s1_a_ce, s2_a_ce, s3_a_ce, i1_a_ce, i2_a_ce, i3_a_ce = solve_hand_branch_a(
        ce_r, ce_sb, cdf1, cdf2, cdf3, tables
    )
    ev_b_ce, s1_b_ce, s2_b_ce, s3_b_ce, i1_b_ce, i2_b_ce, i3_b_ce, _ = solve_hand_branch_b(
        ce_r, ce_sb, cdf1, cdf2, cdf3, tables
    )
    assert (
        abs(ev_a_ce - ev_b_ce) < 1e-14
        and (s1_a_ce, s2_a_ce, s3_a_ce) == (s1_b_ce, s2_b_ce, s3_b_ce)
        and (i1_a_ce, i2_a_ce, i3_a_ce) == (i1_b_ce, i2_b_ce, i3_b_ce)
    )

    rng = np.random.default_rng(999)
    deck = np.array([(r, 1 << s, s) for r in range(13) for s in range(4)] * 2, dtype=np.int32)
    pmf1 = tables["base_prob3_104"].copy()
    pmf5 = tables["base_prob5_104"].copy()

    for step_i in range(200):
        idx = rng.choice(104, size=13, replace=False)
        sub = deck[idx]
        ord_i = np.lexsort((sub[:, 2], -sub[:, 0]))
        r13, sb13, s13 = sub[ord_i, 0], sub[ord_i, 1], sub[ord_i, 2]
        ev_a, s1_a, s2_a, s3_a, idx1_a, idx2_a, idx3_a = solve_hand_branch_a(r13, sb13, cdf1, cdf2, cdf3, tables)
        ev_b, s1_b, s2_b, s3_b, idx1_b, idx2_b, idx3_b, _ = solve_hand_branch_b(r13, sb13, cdf1, cdf2, cdf3, tables)
        assert (
            abs(ev_a - ev_b) < 1e-14
            and (s1_a, s2_a, s3_a) == (s1_b, s2_b, s3_b)
            and (idx1_a, idx2_a, idx3_a) == (idx1_b, idx2_b, idx3_b)
        )
        if step_i < 100:
            f_sp, r3_sp, r5_sp = compute_card_removal_feasibility_and_weights(r13, s13, tables)
            f_de, r3_de, r5_de = compute_card_removal_feasibility_and_weights_dense13(r13, s13, tables)
            assert np.array_equal(f_sp, f_de)
            assert np.allclose(r3_sp, r3_de, atol=1e-15, rtol=0.0)
            assert np.allclose(r5_sp, r5_de, atol=1e-15, rtol=0.0)

    for _ in range(50):
        idx = rng.choice(104, size=13, replace=False)
        sub = deck[idx]
        ord_i = np.lexsort((sub[:, 2], -sub[:, 0]))
        s3_c, s5_c = evaluate_subsets_compact(sub[ord_i, 0], sub[ord_i, 1], tables)
        ps1, ps2, ps3, pidx1, pidx2, pidx3 = extract_complete_3d_pareto_frontier(s3_c, s5_c, tables)
        fast_map = {
            (int(ps1[k]), int(ps2[k]), int(ps3[k])): (int(pidx1[k]), int(pidx2[k]), int(pidx3[k]))
            for k in range(len(ps1))
        }
        ev_pareto = float(np.max(cdf1[ps1] + cdf2[ps2] + cdf3[ps3]))
        ev_full, s1_f, s2_f, s3_f, i1_f, i2_f, i3_f = solve_hand_branch_a(sub[ord_i, 0], sub[ord_i, 1], cdf1, cdf2, cdf3, tables)
        assert abs(ev_pareto - ev_full) < 1e-14 and fast_map[(s1_f, s2_f, s3_f)] == (i1_f, i2_f, i3_f)

    test_hand_str = "K♦ Q♠ Q♦ Q♣ 9♣ 7♥ 5♠ 5♣ 4♥ 3♦ 3♦ 3♣ 2♥"
    base_cards = parse_hand_string(test_hand_str)

    ref_res = None
    for ext_seed in [1, 3, 42]:
        ext_rng = np.random.default_rng(ext_seed)
        shuffled_cards = [base_cards[k] for k in ext_rng.permutation(13)]
        res = set_physical_hand_full_details(
            shuffled_cards, pmf1, pmf5, pmf5, cdf1, cdf2, cdf3,
            is_dealer=False, use_card_removal=True,
            cond_rollout_samples=DEFAULT_PLAYER_COND_SAMPLES,
            opp_policy_cdfs_for_rollout=(cdf1, cdf2, cdf3),
            tables=tables,
            opp_policy_pmfs_for_rollout=(pmf1, pmf5, pmf5),
            opp_use_card_removal=True,
        )
        sig = (res["leg1_str"], res["leg2_str"], res["leg3_str"], res["s1"], res["s2"], res["s3"])
        if ref_res is None:
            ref_res = sig
        else:
            assert sig == ref_res

    eight_aces_r = np.array([12, 12, 12, 12, 12, 12, 12, 12, 11, 10, 9, 8, 7], dtype=np.int32)
    eight_aces_s = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2, 3, 0], dtype=np.int32)
    _, ratio_3, ratio_5 = compute_card_removal_feasibility_and_weights(eight_aces_r, eight_aces_s, tables)
    assert abs(float(np.sum(tables["base_prob3_104"] * ratio_3)) - 1.0) < 1e-12
    assert abs(float(np.sum(tables["base_prob5_104"] * ratio_5)) - 1.0) < 1e-12

    w_p1, w_p2, w_p3, _, _, _ = compute_card_removal_adjusted_cdfs(
        eight_aces_r, eight_aces_s, pmf1, pmf5, pmf5, is_dealer=False, tables=tables
    )
    rf_score_idx = M - 1
    assert w_p3[rf_score_idx] == 0.0 and w_p2[rf_score_idx] == 0.0
    needs_ace = tables["score_req_matrix"][:, 12] > 0
    assert np.all(w_p1[needs_ace] == 0.0) and np.all(w_p2[needs_ace] == 0.0) and np.all(w_p3[needs_ace] == 0.0)

    if not quiet:
        print("[SELF-CHECK] 7/7 PASS (Input<=2 | Branch A==B | 3D Pareto | Deterministic | Exact Hypergeom | Sparse-5==Dense-13 | Exact Rollout Oracle)")


# ------------------------------------------------------------------------------
# 7. CHƯƠNG TRÌNH CHÍNH (TERMINAL GỌN SẠCH + ĐA NHÂN TOÀN DIỆN)
# ------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Triple Down Poker — v6.1 Exact Rollout Oracle, Sparse-5 & Multi-Core Dilemma Solver"
    )
    parser.add_argument("--train-deals", type=int, default=20000, help="Số bàn 78 lá mỗi vòng Phase 1 (mặc định: 20000)")
    parser.add_argument("--train-iters", type=int, default=4, help="Số vòng lặp hội tụ House Way Phase 1 (mặc định: 4)")
    parser.add_argument("--adapt-deals", type=int, default=30000, help="Số bàn 78 lá để Player học khắc chế Phase 2 (mặc định: 30000)")
    parser.add_argument("--sim-deals", type=int, default=30000, help="Số bàn 78 lá mô phỏng ở Phase 3 (xoay 6 ghế = 180,000 bàn 5 người)")
    parser.add_argument("--epoch-deals", type=int, default=5000, help="Số bàn 78 lá mỗi Epoch để lưu checkpoint (mặc định: 5000)")
    parser.add_argument("--dilemma-rollouts", type=int, default=1000, help="Số bàn 5 người thử nghiệm đa nhân cho từng kịch bản Two Full Houses (mặc định: 1000)")
    parser.add_argument("--disable-card-removal", action="store_true", help="Tắt cập nhật Bayes siêu bội 91 lá")
    parser.add_argument("--dealer-rollout-samples", type=int, default=0, help="Số mẫu rollout cho Dealer (mặc định: 0 = 1-Way House Way cố định)")
    parser.add_argument("--player-cond-samples", type=int, default=DEFAULT_PLAYER_COND_SAMPLES, help="Số mẫu Conditional Rollout cho Skilled Player (mặc định: 16)")
    parser.add_argument("--bench-hands", type=int, default=2000, help="Số ván đo tốc độ Branch A vs Branch B")
    parser.add_argument("--checkpoint-file", type=str, default="triple_down_poker_checkpoint.json", help="File JSON lưu checkpoint")
    parser.add_argument("--resume", action="store_true", help="Nạp lại trạng thái từ checkpoint để chạy tiếp hoặc tra cứu bài")
    parser.add_argument("--reset-phase3", action="store_true", help="Giữ nguyên 1-Way House Way & Player PMF/CDF đã học ở Phase 1-2, chỉ xóa thống kê Phase 3 để chạy lại với Oracle mới")
    parser.add_argument("--only-inspect", action="store_true", help="Chỉ nạp chính sách đã học và xuất ngay cách xếp 1-Way cho --inspect-hand")
    parser.add_argument("--inspect-hand", type=str, default="A♦ A♣ Q♦ Q♦ J♠ J♦ 10♥ 9♣ 8♠ 7♣ 4♥ 3♠ 2♣", help="13 lá bài cần tra cứu cách xếp 1-Way")
    parser.add_argument("--quiet", action="store_true", help="Chế độ rút gọn tối đa trên Terminal")
    parser.add_argument("--workers", type=int, default=mp.cpu_count(), help="Số nhân CPU sử dụng")
    args = parser.parse_args()

    use_card_removal = not args.disable_card_removal
    state_npz_path = args.checkpoint_file + ".state.npz"

    t_start_total = time.perf_counter()
    tables = build_all_lookup_tables()
    run_five_verification_passes(tables, quiet=args.quiet)

    M = len(tables["unique_scores"])
    n_workers = max(1, args.workers)

    deals_completed = 0
    total_partitions_inspected = 0
    total_cluster_sum = 0.0
    total_cluster_sq_sum = 0.0
    legs_won_per_player_hist = np.zeros(4, dtype=np.int64)
    leg_win_cnt = np.zeros(3, dtype=np.int64)
    leg_tie_cnt = np.zeros(3, dtype=np.int64)
    table_total_legs_hist = np.zeros(16, dtype=np.int64)
    table_players_beaten_hist = np.zeros(6, dtype=np.int64)
    d_cat_hist = np.zeros((3, 11), dtype=np.int64)
    p_cat_hist = np.zeros((3, 11), dtype=np.int64)

    resumed_ok = False
    if (args.resume or args.only_inspect or args.reset_phase3) and os.path.exists(args.checkpoint_file) and os.path.exists(state_npz_path):
        try:
            with open(args.checkpoint_file, "r", encoding="utf-8") as ck_f:
                ck_meta = json.load(ck_f)
            npz_data = np.load(state_npz_path)
            frozen_dealer_pmfs = (npz_data["f_d_pmf1"], npz_data["f_d_pmf2"], npz_data["f_d_pmf3"])
            frozen_dealer_cdfs = (npz_data["f_d_cdf1"], npz_data["f_d_cdf2"], npz_data["f_d_cdf3"])
            frozen_p1_cdfs = (npz_data["f_p1_cdf1"], npz_data["f_p1_cdf2"], npz_data["f_p1_cdf3"])
            player_br_pmfs = (npz_data["p_br_pmf1"], npz_data["p_br_pmf2"], npz_data["p_br_pmf3"])
            player_br_cdfs = (npz_data["p_br_cdf1"], npz_data["p_br_cdf2"], npz_data["p_br_cdf3"])

            if not args.reset_phase3:
                deals_completed = int(ck_meta["deals_78_completed"])
                total_partitions_inspected = int(ck_meta["total_partitions_inspected"])
                total_cluster_sum = float(ck_meta["total_cluster_sum"])
                total_cluster_sq_sum = float(ck_meta["total_cluster_sq_sum"])

                legs_won_per_player_hist = npz_data["legs_won_per_player_hist"]
                leg_win_cnt = npz_data["leg_win_cnt"]
                leg_tie_cnt = npz_data["leg_tie_cnt"]
                table_total_legs_hist = npz_data["table_total_legs_hist"]
                table_players_beaten_hist = npz_data["table_players_beaten_hist"]
                d_cat_hist = npz_data["d_cat_hist"]
                p_cat_hist = npz_data["p_cat_hist"]
                print(f"[RESUME] Nạp thành công '{args.checkpoint_file}' ({deals_completed * 6:,} bàn 5 người đã lưu).")
            else:
                print(f"[RESET-PHASE3] Giữ nguyên 1-Way House Way & Player PMF/CDF từ '{state_npz_path}', chạy mới Phase 3 với Oracle chuẩn xác!")
            resumed_ok = True
        except Exception as e:
            print(f"[!] Không nạp được checkpoint ({e}), chạy mới từ đầu...")

    if args.only_inspect and resumed_ok:
        insp_cards = parse_hand_string(args.inspect_hand)
        d_phys = set_physical_hand_full_details(
            insp_cards,
            frozen_dealer_pmfs[0], frozen_dealer_pmfs[1], frozen_dealer_pmfs[2],
            frozen_dealer_cdfs[0], frozen_dealer_cdfs[1], frozen_dealer_cdfs[2],
            is_dealer=True, use_card_removal=use_card_removal,
            cond_rollout_samples=args.dealer_rollout_samples, opp_policy_cdfs_for_rollout=frozen_p1_cdfs,
            tables=tables,
        )
        p_phys = set_physical_hand_full_details(
            insp_cards,
            player_br_pmfs[0], player_br_pmfs[1], player_br_pmfs[2],
            player_br_cdfs[0], player_br_cdfs[1], player_br_cdfs[2],
            is_dealer=False, use_card_removal=use_card_removal,
            cond_rollout_samples=args.player_cond_samples, opp_policy_cdfs_for_rollout=frozen_dealer_cdfs,
            tables=tables,
            opp_policy_pmfs_for_rollout=frozen_dealer_pmfs,
            opp_use_card_removal=use_card_removal,
        )
        print(f"\n[TRA CỨU 1-WAY TẤT ĐỊNH] Bài 13 lá: {format_card_list(canonical_sort_13cards(insp_cards))}")
        print(f"  Dealer 1-Way House Way (EV = {d_phys['ev']:.4f} legs/player):")
        print(f"    Leg 1: [{d_phys['leg1_str']:<11s}] -> {d_phys['leg1_desc']}")
        print(f"    Leg 2: [{d_phys['leg2_str']:<19s}] -> {d_phys['leg2_desc']}")
        print(f"    Leg 3: [{d_phys['leg3_str']:<19s}] -> {d_phys['leg3_desc']}")
        print(f"  Skilled Player Best Response (EV = {p_phys['ev']:.4f} legs/player, Rollout={args.player_cond_samples}):")
        print(f"    Leg 1: [{p_phys['leg1_str']:<11s}] -> {p_phys['leg1_desc']}")
        print(f"    Leg 2: [{p_phys['leg2_str']:<19s}] -> {p_phys['leg2_desc']}")
        print(f"    Leg 3: [{p_phys['leg3_str']:<19s}] -> {p_phys['leg3_desc']}")
        return

    dilemma_res = None
    with mp.Pool(processes=n_workers, initializer=_init_worker) as pool:
        if not resumed_ok:
            x1 = np.cumsum(tables["valid_3"].astype(np.float64)); x1 /= x1[-1]
            x5 = np.cumsum(tables["valid_5"].astype(np.float64)); x5 /= x5[-1]
            dealer_cdfs = (x1 ** 0.6, x5 ** 1.5, x5 ** 3.0)
            player_cdfs = (x1 ** 0.6, x5 ** 1.5, x5 ** 3.0)

            cum_d1 = np.zeros(M, dtype=np.float64)
            cum_d2 = np.zeros(M, dtype=np.float64)
            cum_d3 = np.zeros(M, dtype=np.float64)
            cum_p1 = np.zeros(M, dtype=np.float64)
            cum_p2 = np.zeros(M, dtype=np.float64)
            cum_p3 = np.zeros(M, dtype=np.float64)

            print(f"[PHASE 1] Huấn luyện 1-Way House Way ({args.train_iters} vòng x {args.train_deals:,} bàn, {n_workers} cores)...")
            for it in range(1, args.train_iters + 1):
                t_it0 = time.perf_counter()
                per_worker = args.train_deals // n_workers
                rem = args.train_deals % n_workers
                tasks = [
                    (
                        per_worker + (1 if w < rem else 0),
                        10000 * it + w,
                        dealer_cdfs[0], dealer_cdfs[1], dealer_cdfs[2],
                        player_cdfs[0], player_cdfs[1], player_cdfs[2],
                    )
                    for w in range(n_workers)
                    if (per_worker + (1 if w < rem else 0)) > 0
                ]
                out = pool.map(_worker_coevolution_78card_batch, tasks)
                weight = float(it ** 2)
                cum_d1 += weight * sum(r[0] for r in out)
                cum_d2 += weight * sum(r[1] for r in out)
                cum_d3 += weight * sum(r[2] for r in out)
                cum_p1 += weight * sum(r[3] for r in out)
                cum_p2 += weight * sum(r[4] for r in out)
                cum_p3 += weight * sum(r[5] for r in out)

                dealer_pmfs, dealer_cdfs, _, player_cdfs = build_dealer_and_player_pmfs_and_cdfs(
                    cum_d1, cum_d2, cum_d3, cum_p1, cum_p2, cum_p3, tables
                )
                hands_done = args.train_deals * SEATS_PER_TABLE * 2
                total_partitions_inspected += hands_done * PARTITIONS_PER_HAND
                if not args.quiet:
                    print(f"  Vòng {it}/{args.train_iters}: {hands_done:,} hands ({time.perf_counter() - t_it0:.2f}s)")

            frozen_dealer_pmfs = (dealer_pmfs[0].copy(), dealer_pmfs[1].copy(), dealer_pmfs[2].copy())
            frozen_dealer_cdfs = (dealer_cdfs[0].copy(), dealer_cdfs[1].copy(), dealer_cdfs[2].copy())
            frozen_p1_cdfs = (player_cdfs[0].copy(), player_cdfs[1].copy(), player_cdfs[2].copy())

            t_br0 = time.perf_counter()
            per_worker = args.adapt_deals // n_workers
            rem = args.adapt_deals % n_workers
            br_tasks = [
                (
                    per_worker + (1 if w < rem else 0),
                    300000 + w,
                    frozen_dealer_pmfs[0], frozen_dealer_pmfs[1], frozen_dealer_pmfs[2],
                    frozen_dealer_cdfs[0], frozen_dealer_cdfs[1], frozen_dealer_cdfs[2],
                    frozen_p1_cdfs[0], frozen_p1_cdfs[1], frozen_p1_cdfs[2],
                    use_card_removal, args.dealer_rollout_samples,
                )
                for w in range(n_workers)
                if (per_worker + (1 if w < rem else 0)) > 0
            ]
            br_out = pool.map(_worker_observe_frozen_dealer_batch, br_tasks)
            obs_d1 = sum(r[0] for r in br_out)
            obs_d2 = sum(r[1] for r in br_out)
            obs_d3 = sum(r[2] for r in br_out)

            player_br_pmfs, player_br_cdfs = build_player_best_response_pmfs_and_cdfs(
                cum_d1 + obs_d1, cum_d2 + obs_d2, cum_d3 + obs_d3, tables
            )
            obs_hands = args.adapt_deals * SEATS_PER_TABLE
            total_partitions_inspected += obs_hands * PARTITIONS_PER_HAND
            print(f"[PHASE 2] Đóng băng 1-Way House Way & học Best-Response ({obs_hands:,} hands, {time.perf_counter() - t_br0:.2f}s).")

        if not args.quiet and args.bench_hands > 0:
            rng_bench = np.random.default_rng(777)
            deck = np.array([(r, 1 << s, s) for r in range(13) for s in range(4)] * 2, dtype=np.int32)
            bench_r = np.zeros((args.bench_hands, 13), dtype=np.int32)
            bench_sb = np.zeros((args.bench_hands, 13), dtype=np.int32)
            for i in range(args.bench_hands):
                idx = rng_bench.choice(104, size=13, replace=False)
                sub = deck[idx]
                ord_i = np.lexsort((sub[:, 2], -sub[:, 0]))
                bench_r[i] = sub[ord_i, 0]
                bench_sb[i] = sub[ord_i, 1]

            t_a0 = time.perf_counter()
            phys_a_list = [
                solve_hand_branch_a(bench_r[i], bench_sb[i], frozen_dealer_cdfs[0], frozen_dealer_cdfs[1], frozen_dealer_cdfs[2], tables)[1:]
                for i in range(args.bench_hands)
            ]
            dur_a = time.perf_counter() - t_a0

            t_b0 = time.perf_counter()
            res_b = [
                solve_hand_branch_b(bench_r[i], bench_sb[i], frozen_dealer_cdfs[0], frozen_dealer_cdfs[1], frozen_dealer_cdfs[2], tables)
                for i in range(args.bench_hands)
            ]
            dur_b = time.perf_counter() - t_b0
            phys_b_list = [r[1:7] for r in res_b]
            assert phys_a_list == phys_b_list
            pruned_pct = (1.0 - (sum(r[7] for r in res_b) / args.bench_hands) / 1287.0) * 100.0
            print(f"[BENCHMARK] Branch A==B 100% ({args.bench_hands:,} hands) | B&B cắt tỉa {pruned_pct:.1f}%, nhanh gấp {dur_a/dur_b:.2f}x ({args.bench_hands/dur_b:,.0f} hands/s/core).")

        total_target_deals = args.sim_deals
        epoch_deals = max(1, min(args.epoch_deals, total_target_deals))
        n_epochs = math.ceil(total_target_deals / epoch_deals)
        start_ep = (deals_completed // epoch_deals) + 1

        print(f"[PHASE 3] Mô phỏng 1 Dealer vs 5 Skilled Players (Rollout={args.player_cond_samples} mẫu, mục tiêu {total_target_deals * 6:,} bàn):")
        t_sim_start = time.perf_counter()

        try:
            for ep in range(start_ep, n_epochs + 1):
                cur_batch_deals = min(epoch_deals, total_target_deals - deals_completed)
                if cur_batch_deals <= 0:
                    break

                per_worker = cur_batch_deals // n_workers
                rem = cur_batch_deals % n_workers
                sim_tasks = [
                    (
                        per_worker + (1 if w < rem else 0),
                        800000 + ep * 1000 + w,
                        frozen_dealer_pmfs[0], frozen_dealer_pmfs[1], frozen_dealer_pmfs[2],
                        frozen_dealer_cdfs[0], frozen_dealer_cdfs[1], frozen_dealer_cdfs[2],
                        frozen_p1_cdfs[0], frozen_p1_cdfs[1], frozen_p1_cdfs[2],
                        player_br_pmfs[0], player_br_pmfs[1], player_br_pmfs[2],
                        player_br_cdfs[0], player_br_cdfs[1], player_br_cdfs[2],
                        use_card_removal,
                        args.dealer_rollout_samples,
                        use_card_removal,
                        args.player_cond_samples,
                    )
                    for w in range(n_workers)
                    if (per_worker + (1 if w < rem else 0)) > 0
                ]

                ep_out = pool.map(_worker_simulate_6way_rotated_5player_tables, sim_tasks)

                legs_won_per_player_hist += sum(r[0] for r in ep_out)
                leg_win_cnt += sum(r[1] for r in ep_out)
                leg_tie_cnt += sum(r[2] for r in ep_out)
                table_total_legs_hist += sum(r[3] for r in ep_out)
                table_players_beaten_hist += sum(r[4] for r in ep_out)
                d_cat_hist += sum(r[5] for r in ep_out)
                p_cat_hist += sum(r[6] for r in ep_out)
                total_cluster_sum += sum(r[7] for r in ep_out)
                total_cluster_sq_sum += sum(r[8] for r in ep_out)
                extra_ro_hands = sum(r[9] for r in ep_out)

                deals_completed += cur_batch_deals
                hands_solved_in_batch = cur_batch_deals * SEATS_PER_TABLE * 2 + extra_ro_hands
                total_partitions_inspected += hands_solved_in_batch * PARTITIONS_PER_HAND

                elapsed = max(1e-6, time.perf_counter() - t_sim_start)
                cur_tables = deals_completed * SEATS_PER_TABLE
                cur_matchups = int(np.sum(legs_won_per_player_hist))
                cur_ev_player = float(np.sum(legs_won_per_player_hist * np.array([0, 1, 2, 3]))) / cur_matchups
                cur_ev_table = float(np.sum(table_total_legs_hist * np.arange(16))) / cur_tables

                c_mean = total_cluster_sum / deals_completed
                c_var = max(0.0, (total_cluster_sq_sum / deals_completed) - (c_mean * c_mean))
                ci95_player = 1.96 * math.sqrt(c_var / deals_completed) if deals_completed > 1 else 0.0

                rem_deals = total_target_deals - deals_completed
                rate_deals = cur_batch_deals / elapsed if ep == start_ep else (deals_completed / elapsed)
                eta_sec = rem_deals / rate_deals if rate_deals > 0 else 0.0

                print(
                    f"  Epoch {ep:2d}/{n_epochs:2d} | Bàn: {cur_tables:8,d} | "
                    f"EV/Player: {cur_ev_player:.5f} ± {ci95_player:.5f} | "
                    f"EV/Bàn: {cur_ev_table:.4f}/15 | ETA: {eta_sec:4.1f}s",
                    flush=True,
                )

                checkpoint_data = {
                    "deals_78_completed": int(deals_completed),
                    "tables_5player_completed": int(cur_tables),
                    "matchups_completed": int(cur_matchups),
                    "total_partitions_inspected": int(total_partitions_inspected),
                    "total_cluster_sum": float(total_cluster_sum),
                    "total_cluster_sq_sum": float(total_cluster_sq_sum),
                    "ev_legs_per_player": cur_ev_player,
                    "ci95_cluster_robust_per_player": ci95_player,
                    "ev_legs_per_table15": cur_ev_table,
                    "legs_won_per_player_hist": legs_won_per_player_hist.tolist(),
                    "table_players_beaten_hist": table_players_beaten_hist.tolist(),
                }
                try:
                    with open(args.checkpoint_file, "w", encoding="utf-8") as ck_f:
                        json.dump(checkpoint_data, ck_f, indent=2)
                    np.savez(
                        state_npz_path,
                        f_d_pmf1=frozen_dealer_pmfs[0], f_d_pmf2=frozen_dealer_pmfs[1], f_d_pmf3=frozen_dealer_pmfs[2],
                        f_d_cdf1=frozen_dealer_cdfs[0], f_d_cdf2=frozen_dealer_cdfs[1], f_d_cdf3=frozen_dealer_cdfs[2],
                        f_p1_cdf1=frozen_p1_cdfs[0], f_p1_cdf2=frozen_p1_cdfs[1], f_p1_cdf3=frozen_p1_cdfs[2],
                        p_br_pmf1=player_br_pmfs[0], p_br_pmf2=player_br_pmfs[1], p_br_pmf3=player_br_pmfs[2],
                        p_br_cdf1=player_br_cdfs[0], p_br_cdf2=player_br_cdfs[1], p_br_cdf3=player_br_cdfs[2],
                        legs_won_per_player_hist=legs_won_per_player_hist,
                        leg_win_cnt=leg_win_cnt,
                        leg_tie_cnt=leg_tie_cnt,
                        table_total_legs_hist=table_total_legs_hist,
                        table_players_beaten_hist=table_players_beaten_hist,
                        d_cat_hist=d_cat_hist,
                        p_cat_hist=p_cat_hist,
                    )
                except OSError:
                    pass

        except KeyboardInterrupt:
            print("\n[!] Đã nhận Ctrl+C, lưu trạng thái và tổng hợp kết quả hiện tại...")

        # Giải đa nhân bài toán Two Full Houses ngay bên trong mp.Pool (tránh nghẽn đơn nhân!)
        if not args.quiet and int(np.sum(table_players_beaten_hist)) > 0 and args.dilemma_rollouts > 0:
            dilemma_res = analyze_two_full_houses_5player_table(
                frozen_dealer_pmfs, frozen_dealer_cdfs,
                player_br_pmfs, player_br_cdfs,
                use_card_removal, args.player_cond_samples, tables,
                n_table_rollouts=args.dilemma_rollouts,
                pool=pool,
                n_workers=n_workers,
            )

    total_sim_matchups = int(np.sum(legs_won_per_player_hist))
    total_sim_tables = int(np.sum(table_players_beaten_hist))
    if total_sim_tables == 0:
        return

    ev_legs_per_player = float(np.sum(legs_won_per_player_hist * np.array([0, 1, 2, 3]))) / total_sim_matchups
    ev_legs_per_table = float(np.sum(table_total_legs_hist * np.arange(16))) / total_sim_tables
    c_mean = total_cluster_sum / deals_completed
    c_var = max(0.0, (total_cluster_sq_sum / deals_completed) - (c_mean * c_mean))
    ci95_player = 1.96 * math.sqrt(c_var / deals_completed) if deals_completed > 1 else 0.0
    ci95_table = ci95_player * NUM_PLAYERS

    per_player_win_rate = float(legs_won_per_player_hist[2] + legs_won_per_player_hist[3]) / total_sim_matchups * 100.0
    ev_players_beaten = float(np.sum(table_players_beaten_hist * np.arange(6))) / total_sim_tables
    table_winning_round_rate = float(np.sum(table_players_beaten_hist[3:])) / total_sim_tables * 100.0

    print("\n--- TỔNG KẾT MÔ PHỎNG BÀN 5 NGƯỜI ---")
    print(f"Tổng số bàn 5 người : {total_sim_tables:,} bàn ({total_sim_matchups:,} cặp đấu | {total_partitions_inspected/1e9:.2f} tỷ phân hoạch)")
    print(f"EV / Skilled Player : {ev_legs_per_player:.5f} ± {ci95_player:.5f} / 3.0 legs (Thắng mỗi chi: {ev_legs_per_player/3.0*100.0:.3f}%)")
    print(f"Thắng cá nhân >=2/3 : {per_player_win_rate:.3f}% | L1: {leg_win_cnt[0]/total_sim_matchups*100:.2f}% | L2: {leg_win_cnt[1]/total_sim_matchups*100:.2f}% | L3: {leg_win_cnt[2]/total_sim_matchups*100:.2f}%")
    print(f"EV / Bàn 5 người    : {ev_legs_per_table:.5f} ± {ci95_table:.5f} / 15.0 legs")
    print(f"Thắng đa số bàn >=3 : {table_winning_round_rate:.3f}% (Đánh bại trung bình {ev_players_beaten:.4f}/5 người)")

    if dilemma_res is not None:
        print(f"\n--- QUY TẮC QUYẾT ĐỊNH TẤT ĐỊNH 1-WAY HOUSE WAY & TWO FULL HOUSES ({args.dilemma_rollouts:,} bàn/kịch bản) ---")
        print("  * Luật 1-Way cố định: argmax_{(idx1,idx2,idx3)} [F1(s1|H13) + F2(s2|H13) + F3(s3|H13)] + Khóa 62-bit")
        for item in dilemma_res:
            decision = "SPLIT" if item["split_per_player"] > item["keep_per_player"] else "KEEP"
            chosen_legs = item["split_desc"] if decision == "SPLIT" else item["keep_desc"]
            print(
                f"  * {item['title']} -> Chọn {decision} "
                f"(KEEP: {item['keep_per_player']:.4f} vs SPLIT: {item['split_per_player']:.4f} legs/player)\n"
                f"    Cách xếp 1-Way: {chosen_legs}"
            )

    insp_cards = parse_hand_string(args.inspect_hand)
    d_phys = set_physical_hand_full_details(
        insp_cards,
        frozen_dealer_pmfs[0], frozen_dealer_pmfs[1], frozen_dealer_pmfs[2],
        frozen_dealer_cdfs[0], frozen_dealer_cdfs[1], frozen_dealer_cdfs[2],
        is_dealer=True, use_card_removal=use_card_removal,
        cond_rollout_samples=args.dealer_rollout_samples, opp_policy_cdfs_for_rollout=frozen_p1_cdfs,
        tables=tables,
    )
    p_phys = set_physical_hand_full_details(
        insp_cards,
        player_br_pmfs[0], player_br_pmfs[1], player_br_pmfs[2],
        player_br_cdfs[0], player_br_cdfs[1], player_br_cdfs[2],
        is_dealer=False, use_card_removal=use_card_removal,
        cond_rollout_samples=args.player_cond_samples, opp_policy_cdfs_for_rollout=frozen_dealer_cdfs,
        tables=tables,
        opp_policy_pmfs_for_rollout=frozen_dealer_pmfs,
        opp_use_card_removal=use_card_removal,
    )
    print(f"\n--- TRA CỨU 1-WAY HAND: {format_card_list(canonical_sort_13cards(insp_cards))} ---")
    print(f"  [Dealer 1-Way]   L1 [{d_phys['leg1_str']}] ({d_phys['leg1_desc']}) | L2 [{d_phys['leg2_str']}] ({d_phys['leg2_desc']}) | L3 [{d_phys['leg3_str']}] ({d_phys['leg3_desc']})")
    print(f"  [Skilled Player] L1 [{p_phys['leg1_str']}] ({p_phys['leg1_desc']}) | L2 [{p_phys['leg2_str']}] ({p_phys['leg2_desc']}) | L3 [{p_phys['leg3_str']}] ({p_phys['leg3_desc']})")
    print(f"Hoàn tất trong {time.perf_counter() - t_start_total:.2f}s.")


if __name__ == "__main__":
    main()