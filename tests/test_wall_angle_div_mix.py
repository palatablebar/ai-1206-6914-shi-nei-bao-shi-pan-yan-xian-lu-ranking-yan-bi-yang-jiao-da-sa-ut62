from __future__ import annotations

import random
import unittest
from decimal import Decimal

from boulder_gym_rank.wall_angle_div_mix import (
    AngleQuotaSpec,
    WallAngleDivMixCandidate,
    WallAngleDivMixService,
    allocate_angle_quotas_decimal,
)


class TestWallAngleDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = WallAngleDivMixService()

    def test_decimal_largest_remainder_quota_conservation(self) -> None:
        # Three equal thirds for K=10: naive rounding gives 3+3+3=9 != 10.
        alloc = allocate_angle_quotas_decimal(
            {"slab": Decimal("1"), "vertical": Decimal("1"), "overhang": Decimal("1")},
            target_k=10,
        )
        self.assertTrue(alloc.conserved)
        self.assertEqual(alloc.total_allocated, 10)
        self.assertEqual(sum(alloc.quotas_by_angle.values()), 10)
        self.assertEqual(sorted(alloc.quotas_by_angle.values()), [3, 3, 4])

    def test_sliding_window_prevents_consecutive_same_angle(self) -> None:
        cands = [
            WallAngleDivMixCandidate("O1", "overhang", 0.99),
            WallAngleDivMixCandidate("O2", "overhang", 0.98),
            WallAngleDivMixCandidate("O3", "overhang", 0.97),
            WallAngleDivMixCandidate("V1", "vertical", 0.85),
            WallAngleDivMixCandidate("V2", "vertical", 0.84),
            WallAngleDivMixCandidate("S1", "slab", 0.80),
            WallAngleDivMixCandidate("S2", "slab", 0.79),
            WallAngleDivMixCandidate("R1", "roof", 0.75),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"slab": "0.25", "vertical": "0.25", "overhang": "0.35", "roof": "0.15"},
            target_k=8,
            window_size=2,
            max_consecutive_same_angle=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual(len(res.entries), 8)
        self.assertEqual(res.max_consecutive_observed, 1)
        for idx in range(1, len(res.entries)):
            self.assertNotEqual(res.entries[idx].wall_angle_type, res.entries[idx - 1].wall_angle_type)

    def test_quota_redistribution_when_one_angle_short(self) -> None:
        cands = [
            WallAngleDivMixCandidate("V1", "vertical", 0.95),
            WallAngleDivMixCandidate("V2", "vertical", 0.90),
            WallAngleDivMixCandidate("V3", "vertical", 0.85),
            WallAngleDivMixCandidate("S1", "slab", 0.80),
            WallAngleDivMixCandidate("S2", "slab", 0.75),
            WallAngleDivMixCandidate("R1", "roof", 0.70),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"slab": "0.20", "vertical": "0.20", "overhang": "0.40", "roof": "0.20"},
            target_k=6,
            window_size=2,
            max_consecutive_same_angle=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertTrue(res.allocation.conserved)
        self.assertEqual(res.allocation.total_allocated, 6)
        self.assertEqual(len(res.entries), 6)

    def test_homogeneous_pool_relaxes_window_without_dropping_items(self) -> None:
        cands = [WallAngleDivMixCandidate(f"V{i}", "vertical", 0.9 - i * 0.05) for i in range(4)]
        spec = AngleQuotaSpec(
            angle_ratios={"vertical": "1.0"},
            target_k=4,
            window_size=3,
            max_consecutive_same_angle=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual(len(res.entries), 4)
        self.assertGreater(res.relaxed_count, 0)

    def test_empty_candidates_returns_empty_conserved_result(self) -> None:
        spec = AngleQuotaSpec(angle_ratios={"slab": "0.5", "vertical": "0.5"}, target_k=5)
        res = self.svc.diversify([], spec)
        self.assertEqual(len(res.entries), 0)
        self.assertTrue(res.allocation.conserved)
        self.assertEqual(res.allocation.total_allocated, 0)

    def test_input_permutation_invariance(self) -> None:
        cands = [
            WallAngleDivMixCandidate("S1", "slab", 0.91),
            WallAngleDivMixCandidate("V1", "vertical", 0.90),
            WallAngleDivMixCandidate("O1", "overhang", 0.89),
            WallAngleDivMixCandidate("R1", "roof", 0.88),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"slab": "0.25", "vertical": "0.25", "overhang": "0.25", "roof": "0.25"},
            target_k=4,
            window_size=2,
            max_consecutive_same_angle=1,
        )
        r1 = self.svc.diversify(cands, spec)
        r2 = self.svc.diversify(list(reversed(cands)), spec)
        self.assertEqual([e.route_id for e in r1.entries], [e.route_id for e in r2.entries])

    def test_sliding_window_counts_exact_configured_length(self) -> None:
        # window_size=3, max_consecutive=2: V,V,O then V must be allowed, because the
        # 3-window ending at the candidate is [V,O,V] (2 verticals, within limit).
        # The off-by-one window counted 4 positions ([V,V,O,V]) and wrongly blocked it.
        cands = [
            WallAngleDivMixCandidate("V1", "vertical", 0.90),
            WallAngleDivMixCandidate("V2", "vertical", 0.85),
            WallAngleDivMixCandidate("O1", "overhang", 0.80),
            WallAngleDivMixCandidate("V3", "vertical", 0.75),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"vertical": "0.75", "overhang": "0.25"},
            target_k=4,
            window_size=3,
            max_consecutive_same_angle=2,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual([e.route_id for e in res.entries], ["V1", "V2", "O1", "V3"])
        self.assertFalse(res.entries[3].constraint_relaxed)
        self.assertEqual(res.entries[3].mix_reason, "QUOTA_AND_WINDOW_OK")
        self.assertEqual(res.window_violations_after, 0)

    def test_window_violation_counter_uses_exact_window_length(self) -> None:
        from boulder_gym_rank.wall_angle_div_mix.contracts import DiversifiedRouteEntry

        def entry(rid: str, ang: str, pos: int) -> DiversifiedRouteEntry:
            return DiversifiedRouteEntry(
                route_id=rid,
                wall_angle_type=ang,
                final_position=pos,
                rerank_score=1.0,
                send_probability=0.5,
                v_grade=3,
                constraint_relaxed=False,
                mix_reason="QUOTA_AND_WINDOW_OK",
            )

        # [V,V,O,V]: the exact 3-window ending at the last V holds 2 verticals (<= 2).
        within = [entry("V1", "vertical", 1), entry("V2", "vertical", 2),
                  entry("O1", "overhang", 3), entry("V3", "vertical", 4)]
        self.assertEqual(
            WallAngleDivMixService._count_window_violations(within, win_len=3, max_streak=2),
            0,
        )
        # [V,V,V]: the exact 3-window holds 3 verticals (> 2) -> exactly one violation.
        breach = [entry("V1", "vertical", 1), entry("V2", "vertical", 2),
                  entry("V3", "vertical", 3)]
        self.assertEqual(
            WallAngleDivMixService._count_window_violations(breach, win_len=3, max_streak=2),
            1,
        )

    def test_same_setter_staggered_when_possible(self) -> None:
        cands = [
            WallAngleDivMixCandidate("A1", "overhang", 0.90, setter_id="setter_x"),
            WallAngleDivMixCandidate("A2", "vertical", 0.85, setter_id="setter_x"),
            WallAngleDivMixCandidate("B1", "slab", 0.80, setter_id="setter_y"),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"overhang": "0.34", "vertical": "0.33", "slab": "0.33"},
            target_k=3,
            window_size=3,
            max_consecutive_same_angle=1,
            max_consecutive_same_setter=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual([e.route_id for e in res.entries], ["A1", "B1", "A2"])
        self.assertEqual(res.max_consecutive_setter_observed, 1)
        for entry in res.entries:
            self.assertFalse(entry.constraint_relaxed)
            self.assertEqual(entry.mix_reason, "QUOTA_AND_WINDOW_OK")

    def test_same_setter_relaxes_with_reason_when_unavoidable(self) -> None:
        cands = [
            WallAngleDivMixCandidate("R1", "slab", 0.90, setter_id="setter_x"),
            WallAngleDivMixCandidate("R2", "vertical", 0.80, setter_id="setter_x"),
            WallAngleDivMixCandidate("R3", "overhang", 0.70, setter_id="setter_x"),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"slab": "0.34", "vertical": "0.33", "overhang": "0.33"},
            target_k=3,
            window_size=3,
            max_consecutive_same_angle=1,
            max_consecutive_same_setter=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual(len(res.entries), 3)
        self.assertEqual(res.max_consecutive_setter_observed, 3)
        self.assertFalse(res.entries[0].constraint_relaxed)
        for entry in res.entries[1:]:
            self.assertTrue(entry.constraint_relaxed)
            self.assertEqual(entry.mix_reason, "SETTER_STAGGER_RELAXED")
        self.assertEqual(res.relaxed_count, 2)

    def test_angle_hard_cap_never_exceeded(self) -> None:
        # Angle B has zero quota weight: the hard cap forbids picking it even when the
        # sliding window blocks every quota-carrying A candidate.
        cands = [
            WallAngleDivMixCandidate("A1", "angle_a", 0.90),
            WallAngleDivMixCandidate("A2", "angle_a", 0.80),
            WallAngleDivMixCandidate("B1", "angle_b", 0.70),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"angle_a": "1.0"},
            target_k=2,
            window_size=3,
            max_consecutive_same_angle=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual([e.route_id for e in res.entries], ["A1", "A2"])
        self.assertEqual(res.angle_distribution, {"angle_a": 2})
        for ang, count in res.angle_distribution.items():
            self.assertLessEqual(count, res.allocation.quotas_by_angle[ang])
        self.assertTrue(res.entries[1].constraint_relaxed)
        self.assertEqual(res.entries[1].mix_reason, "SLIDING_WINDOW_RELAXED")

    def test_selected_counts_always_within_quota_hard_cap(self) -> None:
        # Concentrated pool: quota redistribution must stay the sole source of slots.
        cands = [WallAngleDivMixCandidate(f"V{i}", "vertical", 0.9 - i * 0.01) for i in range(6)]
        cands.append(WallAngleDivMixCandidate("S1", "slab", 0.50))
        spec = AngleQuotaSpec(
            angle_ratios={"vertical": "0.5", "slab": "0.5"},
            target_k=5,
            window_size=2,
            max_consecutive_same_angle=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual(len(res.entries), 5)
        self.assertEqual(res.angle_distribution, {"vertical": 4, "slab": 1})
        for ang, count in res.angle_distribution.items():
            self.assertLessEqual(count, res.allocation.quotas_by_angle[ang])

    def test_input_permutation_invariance_with_setters_and_shuffles(self) -> None:
        cands = [
            WallAngleDivMixCandidate("O1", "overhang", 0.99, 0.91, 4, "setter_x"),
            WallAngleDivMixCandidate("O2", "overhang", 0.98, 0.90, 5, "setter_y"),
            WallAngleDivMixCandidate("V1", "vertical", 0.95, 0.88, 3, "setter_x"),
            WallAngleDivMixCandidate("V2", "vertical", 0.94, 0.87, 4, "setter_z"),
            WallAngleDivMixCandidate("S1", "slab", 0.90, 0.80, 2, "setter_y"),
            WallAngleDivMixCandidate("S2", "slab", 0.89, 0.79, 3, "setter_z"),
            WallAngleDivMixCandidate("R1", "roof", 0.85, 0.70, 5, "setter_x"),
            WallAngleDivMixCandidate("R2", "roof", 0.84, 0.69, 6, "setter_y"),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"slab": "0.25", "vertical": "0.25", "overhang": "0.25", "roof": "0.25"},
            target_k=6,
            window_size=3,
            max_consecutive_same_angle=1,
            max_consecutive_same_setter=1,
        )
        baseline = self.svc.diversify(cands, spec)
        base_signature = [
            (e.route_id, e.final_position, e.mix_reason, e.constraint_relaxed)
            for e in baseline.entries
        ]
        for seed in range(6):
            shuffled = list(cands)
            random.Random(seed).shuffle(shuffled)
            rerun = self.svc.diversify(shuffled, spec)
            rerun_signature = [
                (e.route_id, e.final_position, e.mix_reason, e.constraint_relaxed)
                for e in rerun.entries
            ]
            self.assertEqual(base_signature, rerun_signature)
            self.assertEqual(
                baseline.allocation.quotas_by_angle, rerun.allocation.quotas_by_angle
            )

    def test_invalid_negative_ratio_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            allocate_angle_quotas_decimal({"slab": "-0.2", "vertical": "1.2"}, target_k=5)


if __name__ == "__main__":
    unittest.main()
