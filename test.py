#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test.py — Bộ sinh ngẫu nhiên 13 lá bài & bàn 6 tụ (1 Dealer + 5 Skilled Players)
từ bộ bài đôi 104 lá cho Triple Down Poker, tích hợp tự động chấm điểm & giải 1-Way House Way.
"""

import argparse
import os
from typing import List, Tuple
import numpy as np

import solver as solver


def build_full_104_deck() -> List[Tuple[int, int]]:
    """Tạo bộ bài đôi chuẩn 104 lá (mỗi cặp Rank-Suit xuất hiện đúng 2 lần)."""
    return [(r, s) for r in range(13) for s in range(4)] * 2


def matches_hand_filter(
    cards13: List[Tuple[int, int]],
    filter_type: str,
    tables: dict,
) -> bool:
    """Kiểm tra xem bộ 13 lá có thỏa bộ lọc thế bài đặc biệt hay không."""
    if filter_type == "any":
        return True

    c_sorted = solver.canonical_sort_13cards(cards13)
    r13 = np.array([c[0] for c in c_sorted], dtype=np.int32)
    sb13 = np.array([1 << c[1] for c in c_sorted], dtype=np.int32)
    _, s5_c = solver.evaluate_subsets_compact(r13, sb13, tables)
    cats5 = tables["compact_to_cat"][s5_c]

    if filter_type == "five-of-a-kind":
        return bool(np.any(cats5 == 9))
    if filter_type == "royal-flush":
        return bool(np.any(cats5 == 10))
    if filter_type == "straight-flush":
        return bool(np.any((cats5 == 8) | (cats5 == 10)))
    if filter_type == "four-of-a-kind":
        return bool(np.any(cats5 == 7))
    if filter_type == "two-full-houses":
        p5a = tables["part_idx5a"]
        p5b = tables["part_idx5b"]
        return bool(np.any((cats5[p5a] == 6) & (cats5[p5b] == 6)))
    return True


def sample_random_13card_hand(
    rng: np.random.Generator,
    deck104: List[Tuple[int, int]],
    filter_type: str,
    tables: dict,
    max_attempts: int = 200000,
) -> List[Tuple[int, int]]:
    """Rút ngẫu nhiên 13 lá bài hợp lệ từ bộ 104 lá (có hỗ trợ lọc thế bài hiếm)."""
    for _ in range(max_attempts):
        idx = rng.choice(104, size=13, replace=False)
        hand = [deck104[i] for i in idx]
        if matches_hand_filter(hand, filter_type, tables):
            return solver.canonical_sort_13cards(hand)
    raise RuntimeError(f"Không tìm thấy bộ bài thỏa filter='{filter_type}' sau {max_attempts:,} lần rút.")


def load_saved_policy_if_available(checkpoint_file: str, tables: dict):
    """Nạp bộ trọng số 1-Way House Way từ file .state.npz nếu có, hoặc tạo prior chuẩn."""
    state_npz_path = checkpoint_file + ".state.npz"
    if os.path.exists(state_npz_path):
        npz = np.load(state_npz_path)
        return (
            True,
            state_npz_path,
            (npz["f_d_pmf1"], npz["f_d_pmf2"], npz["f_d_pmf3"]),
            (npz["f_d_cdf1"], npz["f_d_cdf2"], npz["f_d_cdf3"]),
            (npz["f_p1_cdf1"], npz["f_p1_cdf2"], npz["f_p1_cdf3"]),
            (npz["p_br_pmf1"], npz["p_br_pmf2"], npz["p_br_pmf3"]),
            (npz["p_br_cdf1"], npz["p_br_cdf2"], npz["p_br_cdf3"]),
        )

    x1 = np.cumsum(tables["valid_3"].astype(np.float64)); x1 /= x1[-1]
    x5 = np.cumsum(tables["valid_5"].astype(np.float64)); x5 /= x5[-1]
    cdfs = (x1 ** 0.6, x5 ** 1.5, x5 ** 3.0)
    pmfs = (
        np.diff(np.concatenate(([0.0], cdfs[0]))),
        np.diff(np.concatenate(([0.0], cdfs[1]))),
        np.diff(np.concatenate(([0.0], cdfs[2]))),
    )
    return False, "prior mặc định", pmfs, cdfs, cdfs, pmfs, cdfs


def main():
    parser = argparse.ArgumentParser(
        description="Bộ sinh ngẫu nhiên 13 lá bài & bàn chơi 6 ghế (1 Dealer + 5 Players) từ bộ bài đôi 104 lá"
    )
    parser.add_argument(
        "-n", "--num-hands", type=int, default=10,
        help="Số lượng bộ bài 13 lá ngẫu nhiên cần sinh (mặc định: 10)"
    )
    parser.add_argument(
        "--tables", type=int, default=0,
        help="Nếu > 0: sinh nguyên bàn 6 tụ (1 Dealer + 5 Skilled Players = 78/104 lá) và chấm điểm đối kháng trực tiếp"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Seed ngẫu nhiên (mặc định: None = ngẫu nhiên mới mỗi lần chạy)"
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="any",
        choices=["any", "two-full-houses", "four-of-a-kind", "five-of-a-kind", "straight-flush", "royal-flush"],
        help="Chỉ sinh các bộ bài 13 lá chứa thế bài đặc biệt (mặc định: any)"
    )
    parser.add_argument(
        "--no-solve", action="store_true",
        help="Chỉ in chuỗi 13 lá bài ngẫu nhiên, không giải cách xếp 3 chi"
    )
    parser.add_argument(
        "--player-cond-samples", type=int, default=16,
        help="Số mẫu Conditional Rollout cho Skilled Player khi giải bài (mặc định: 16)"
    )
    parser.add_argument(
        "--checkpoint-file", type=str, default="triple_down_competition_4h.json",
        help="File checkpoint để nạp chính sách 1-Way House Way (mặc định: triple_down_competition_4h.json)"
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    deck104 = build_full_104_deck()
    tables = solver.build_all_lookup_tables()

    ck_file = args.checkpoint_file
    if not os.path.exists(ck_file + ".state.npz") and os.path.exists("triple_down_poker_checkpoint.json.state.npz"):
        ck_file = "triple_down_poker_checkpoint.json"

    _, src_name, f_d_pmfs, f_d_cdfs, f_p1_cdfs, p_br_pmfs, p_br_cdfs = load_saved_policy_if_available(
        ck_file, tables
    )

    if args.tables > 0:
        print(f"=== SINH NGẪU NHIÊN {args.tables} BÀN CHƠI 6 TỤ (78/104 LÁ) | Nguồn Policy: {src_name} ===")
        for t_idx in range(1, args.tables + 1):
            perm = rng.choice(104, size=78, replace=False)
            dealer_cards = solver.canonical_sort_13cards([deck104[i] for i in perm[:13]])
            d_res = solver.set_physical_hand_full_details(
                dealer_cards,
                f_d_pmfs[0], f_d_pmfs[1], f_d_pmfs[2],
                f_d_cdfs[0], f_d_cdfs[1], f_d_cdfs[2],
                is_dealer=True, use_card_removal=True, cond_rollout_samples=0,
                opp_policy_cdfs_for_rollout=f_p1_cdfs, tables=tables,
            )
            print(f"\n[BÀN #{t_idx}]")
            print(f"  Dealer (13 lá) : {solver.format_card_list(dealer_cards)}")
            print(
                f"  -> 1-Way Set   : L1 [{d_res['leg1_str']}] ({d_res['leg1_desc']}) | "
                f"L2 [{d_res['leg2_str']}] ({d_res['leg2_desc']}) | "
                f"L3 [{d_res['leg3_str']}] ({d_res['leg3_desc']})"
            )

            table_dealer_wins = 0
            players_beaten = 0
            for p_i in range(1, 6):
                p_cards = solver.canonical_sort_13cards([deck104[i] for i in perm[p_i * 13 : (p_i + 1) * 13]])
                p_res = solver.set_physical_hand_full_details(
                    p_cards,
                    p_br_pmfs[0], p_br_pmfs[1], p_br_pmfs[2],
                    p_br_cdfs[0], p_br_cdfs[1], p_br_cdfs[2],
                    is_dealer=False, use_card_removal=True,
                    cond_rollout_samples=args.player_cond_samples,
                    opp_policy_cdfs_for_rollout=f_d_cdfs, tables=tables,
                    opp_policy_pmfs_for_rollout=f_d_pmfs, opp_use_card_removal=True,
                )
                w1 = int(d_res["s1"] >= p_res["s1"])
                w2 = int(d_res["s2"] >= p_res["s2"])
                w3 = int(d_res["s3"] >= p_res["s3"])
                d_legs = w1 + w2 + w3
                table_dealer_wins += d_legs
                if d_legs >= 2:
                    players_beaten += 1
                print(
                    f"  Player {p_i} ({d_legs}/3 cho Dealer): {solver.format_card_list(p_cards)}\n"
                    f"     -> Best-Resp: L1 [{p_res['leg1_str']}] ({p_res['leg1_desc']}) | "
                    f"L2 [{p_res['leg2_str']}] ({p_res['leg2_desc']}) | "
                    f"L3 [{p_res['leg3_str']}] ({p_res['leg3_desc']})"
                )
            print(f"  => KẾT QUẢ BÀN #{t_idx}: Dealer thắng {table_dealer_wins}/15 legs, đánh bại {players_beaten}/5 Skilled Players.")
        return

    print(f"=== SINH {args.num_hands} BỘ BÀI 13 LÁ NGẪU NHIÊN (Filter: {args.filter} | Policy: {src_name}) ===")
    for h_idx in range(1, args.num_hands + 1):
        hand = sample_random_13card_hand(rng, deck104, args.filter, tables)
        hand_str = solver.format_card_list(hand)
        if args.no_solve:
            print(f"Hand #{h_idx:2d}: {hand_str}")
            continue

        d_res = solver.set_physical_hand_full_details(
            hand,
            f_d_pmfs[0], f_d_pmfs[1], f_d_pmfs[2],
            f_d_cdfs[0], f_d_cdfs[1], f_d_cdfs[2],
            is_dealer=True, use_card_removal=True, cond_rollout_samples=0,
            opp_policy_cdfs_for_rollout=f_p1_cdfs, tables=tables,
        )
        p_res = solver.set_physical_hand_full_details(
            hand,
            p_br_pmfs[0], p_br_pmfs[1], p_br_pmfs[2],
            p_br_cdfs[0], p_br_cdfs[1], p_br_cdfs[2],
            is_dealer=False, use_card_removal=True,
            cond_rollout_samples=args.player_cond_samples,
            opp_policy_cdfs_for_rollout=f_d_cdfs, tables=tables,
            opp_policy_pmfs_for_rollout=f_d_pmfs, opp_use_card_removal=True,
        )
        same_setting = (
            d_res["idx1"] == p_res["idx1"]
            and d_res["idx2"] == p_res["idx2"]
            and d_res["idx3"] == p_res["idx3"]
        )
        diff_tag = "GIỐNG NHAU" if same_setting else "KHÁC NHAU (Player đổi chiến thuật khắc chế!)"
        print(f"\n[Hand #{h_idx:2d}] {hand_str}  --> ({diff_tag})")
        print(
            f"  Dealer 1-Way (EV={d_res['ev']:.4f}) : "
            f"L1 [{d_res['leg1_str']:<11s}] ({d_res['leg1_desc']}) | "
            f"L2 [{d_res['leg2_str']:<19s}] ({d_res['leg2_desc']}) | "
            f"L3 [{d_res['leg3_str']:<19s}] ({d_res['leg3_desc']})"
        )
        print(
            f"  Player BR    (EV={p_res['ev']:.4f}) : "
            f"L1 [{p_res['leg1_str']:<11s}] ({p_res['leg1_desc']}) | "
            f"L2 [{p_res['leg2_str']:<19s}] ({p_res['leg2_desc']}) | "
            f"L3 [{p_res['leg3_str']:<19s}] ({p_res['leg3_desc']})"
        )


if __name__ == "__main__":
    main()