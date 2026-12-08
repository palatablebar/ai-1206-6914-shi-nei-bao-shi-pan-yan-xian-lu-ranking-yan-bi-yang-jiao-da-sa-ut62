from __future__ import annotations

from collections import Counter
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from typing import Iterable

from boulder_gym_rank.wall_angle_div_mix.contracts import (
    CANONICAL_WALL_ANGLES,
    AngleQuotaAllocation,
    AngleQuotaSpec,
    DiversifiedRouteEntry,
    WallAngleDivMixCandidate,
    WallAngleMixResult,
)


def _to_decimal(raw_val: Decimal | str | float | int) -> Decimal:
    if isinstance(raw_val, Decimal):
        return raw_val
    try:
        return Decimal(str(raw_val))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid Decimal ratio value: {raw_val!r}") from exc


def allocate_angle_quotas_decimal(
    angle_ratios: dict[str, Decimal | str | float],
    target_k: int,
    available_counts: dict[str, int] | None = None,
) -> AngleQuotaAllocation:
    """Allocate integer slot quotas using Decimal arithmetic and the Largest Remainder Method.

    Ensures sum(quotas_by_angle.values()) == effective_target_k without float rounding drift.
    """
    if target_k < 0:
        raise ValueError("target_k must be non-negative.")
    if not angle_ratios:
        raise ValueError("angle_ratios must not be empty.")

    dec_weights: dict[str, Decimal] = {}
    for angle, raw in angle_ratios.items():
        val = _to_decimal(raw)
        if val < Decimal("0"):
            raise ValueError(f"Negative quota weight for {angle!r}: {val}")
        dec_weights[str(angle).strip().lower()] = val

    total_weight = sum(dec_weights.values(), Decimal("0"))
    if total_weight <= Decimal("0"):
        raise ValueError("Sum of angle_ratios must be strictly positive.")

    norm_weights = {angle: weight / total_weight for angle, weight in dec_weights.items()}

    if available_counts is not None:
        max_possible = sum(max(0, available_counts.get(ang, 0)) for ang in norm_weights)
        effective_k = min(target_k, max_possible)
    else:
        effective_k = target_k

    if effective_k == 0:
        zeros = {ang: 0 for ang in norm_weights}
        return AngleQuotaAllocation(
            target_k=0,
            quotas_by_angle=zeros,
            exact_remainders={ang: "0" for ang in norm_weights},
            total_allocated=0,
            conserved=True,
        )

    k_dec = Decimal(effective_k)
    floors: dict[str, int] = {}
    remainders: dict[str, Decimal] = {}

    for angle, weight in norm_weights.items():
        exact = weight * k_dec
        cap = available_counts.get(angle, effective_k) if available_counts is not None else effective_k
        floor_val = int(exact.to_integral_value(rounding=ROUND_DOWN))
        if floor_val > cap:
            floor_val = cap
        floors[angle] = floor_val
        remainders[angle] = exact - Decimal(floor_val)

    remaining_slots = effective_k - sum(floors.values())
    order = sorted(
        norm_weights.keys(),
        key=lambda ang: (-remainders[ang], -norm_weights[ang], ang),
    )

    guard = 0
    while remaining_slots > 0 and guard < effective_k * len(order) + 4:
        progressed = False
        for angle in order:
            if remaining_slots <= 0:
                break
            cap = available_counts.get(angle, effective_k) if available_counts is not None else effective_k
            if floors[angle] < cap:
                floors[angle] += 1
                remaining_slots -= 1
                progressed = True
        if not progressed:
            break
        guard += 1

    total_allocated = sum(floors.values())
    return AngleQuotaAllocation(
        target_k=effective_k,
        quotas_by_angle=floors,
        exact_remainders={ang: str(remainders[ang].quantize(Decimal("0.0001"))) for ang in norm_weights},
        total_allocated=total_allocated,
        conserved=(total_allocated == effective_k),
    )


class WallAngleDivMixService:
    """Diversify ranked boulder routes using conserved angle quotas and sliding-window rules.

    Compromise ladder (hardest constraint first):
    1. Per-angle quota is a HARD cap: selected counts never exceed allocated slots.
    2. Angle sliding window of exactly ``window_size`` positions is honored when possible.
    3. Same-setter routes are staggered (never lined up consecutively) when possible.
    Relaxations happen in reverse order (setter first, then angle window) and every
    compromised pick is annotated with its reason in ``mix_reason``.
    """

    def diversify(
        self,
        candidates: Iterable[WallAngleDivMixCandidate],
        spec: AngleQuotaSpec,
    ) -> WallAngleMixResult:
        """Greedily pick routes balancing relevance, angle quotas, and non-consecutive walls."""
        pool = sorted(
            list(candidates),
            key=lambda c: (-float(c.rerank_score), -float(c.send_probability), c.route_id),
        )
        if not pool or spec.target_k <= 0:
            empty_alloc = allocate_angle_quotas_decimal(spec.angle_ratios, 0, {})
            return WallAngleMixResult(
                entries=(),
                allocation=empty_alloc,
                max_consecutive_observed=0,
                window_violations_after=0,
                relaxed_count=0,
                angle_distribution={},
                max_consecutive_setter_observed=0,
            )

        avail_counts: Counter[str] = Counter(c.wall_angle_type for c in pool)
        ratios = dict(spec.angle_ratios)
        for ang in avail_counts:
            if ang not in ratios:
                ratios[ang] = Decimal("0")

        # Stripped/filtered routes reshape the rerank pool: every ratio angle gets an
        # explicit availability (0 when no candidate remains) so quotas redistribute
        # across available angles instead of leaking into phantom slots.
        full_availability = {ang: int(avail_counts.get(ang, 0)) for ang in ratios}
        allocation = allocate_angle_quotas_decimal(
            ratios,
            target_k=spec.target_k,
            available_counts=full_availability,
        )
        remaining_quota = dict(allocation.quotas_by_angle)
        selected: list[DiversifiedRouteEntry] = []
        used_ids: set[str] = set()
        target_total = min(spec.target_k, len(pool))
        win_len = max(1, int(spec.window_size))
        max_streak = max(1, int(spec.max_consecutive_same_angle))
        max_setter_streak = max(1, int(spec.max_consecutive_same_setter))

        for pos in range(1, target_total + 1):
            # Window of exactly win_len positions including the candidate: only the
            # trailing win_len - 1 selected entries participate in the check.
            if win_len >= 2:
                recent_angles = [e.wall_angle_type for e in selected[-(win_len - 1):]]
            else:
                recent_angles = []
            trailing_same = self._trailing_streak(selected)
            trailing_setter = self._trailing_setter_streak(selected)

            picked, relaxed, reason = self._pick_next_candidate(
                pool=pool,
                used_ids=used_ids,
                remaining_quota=remaining_quota,
                recent_angles=recent_angles,
                trailing_same=trailing_same,
                trailing_setter=trailing_setter,
                max_streak=max_streak,
                max_setter_streak=max_setter_streak,
                win_len=win_len,
            )
            if picked is None:
                break

            used_ids.add(picked.route_id)
            if remaining_quota.get(picked.wall_angle_type, 0) > 0:
                remaining_quota[picked.wall_angle_type] -= 1

            selected.append(
                DiversifiedRouteEntry(
                    route_id=picked.route_id,
                    wall_angle_type=picked.wall_angle_type,
                    final_position=pos,
                    rerank_score=float(picked.rerank_score),
                    send_probability=float(picked.send_probability),
                    v_grade=int(picked.v_grade),
                    constraint_relaxed=relaxed,
                    mix_reason=reason,
                    setter_id=picked.setter_id,
                )
            )

        dist = dict(Counter(e.wall_angle_type for e in selected))
        max_obs = self._compute_max_streak(selected)
        max_setter_obs = self._compute_max_setter_streak(selected)
        win_viols = self._count_window_violations(selected, win_len, max_streak)
        relaxed_cnt = sum(1 for e in selected if e.constraint_relaxed)

        return WallAngleMixResult(
            entries=tuple(selected),
            allocation=allocation,
            max_consecutive_observed=max_obs,
            window_violations_after=win_viols,
            relaxed_count=relaxed_cnt,
            angle_distribution=dist,
            max_consecutive_setter_observed=max_setter_obs,
        )

    @staticmethod
    def _trailing_streak(selected: list[DiversifiedRouteEntry]) -> tuple[str | None, int]:
        if not selected:
            return None, 0
        last_ang = selected[-1].wall_angle_type
        streak = 0
        for item in reversed(selected):
            if item.wall_angle_type == last_ang:
                streak += 1
            else:
                break
        return last_ang, streak

    @staticmethod
    def _trailing_setter_streak(selected: list[DiversifiedRouteEntry]) -> tuple[str | None, int]:
        if not selected:
            return None, 0
        last_setter = selected[-1].setter_id
        if not last_setter:
            return None, 0
        streak = 0
        for item in reversed(selected):
            if item.setter_id and item.setter_id == last_setter:
                streak += 1
            else:
                break
        return last_setter, streak

    @staticmethod
    def _pick_next_candidate(
        pool: list[WallAngleDivMixCandidate],
        used_ids: set[str],
        remaining_quota: dict[str, int],
        recent_angles: list[str],
        trailing_same: tuple[str | None, int],
        trailing_setter: tuple[str | None, int],
        max_streak: int,
        max_setter_streak: int,
        win_len: int,
    ) -> tuple[WallAngleDivMixCandidate | None, bool, str]:
        last_ang, streak_len = trailing_same
        last_setter, setter_streak_len = trailing_setter
        window_counts = Counter(recent_angles)

        def angle_window_ok(ang: str) -> bool:
            if last_ang == ang and streak_len >= max_streak:
                return False
            if win_len >= 2 and window_counts.get(ang, 0) >= max(1, max_streak):
                return False
            return True

        def setter_ok(setter_id: str) -> bool:
            if not setter_id or last_setter is None:
                return True
            return not (setter_id == last_setter and setter_streak_len >= max_setter_streak)

        def quota_open(cand: WallAngleDivMixCandidate) -> bool:
            return cand.route_id not in used_ids and remaining_quota.get(cand.wall_angle_type, 0) > 0

        # Tier 1: quota headroom + angle window + setter stagger all respected.
        for cand in pool:
            if quota_open(cand) and angle_window_ok(cand.wall_angle_type) and setter_ok(cand.setter_id):
                return cand, False, "QUOTA_AND_WINDOW_OK"

        # Tier 2: keep quota hard cap and angle window; yield same-setter staggering.
        for cand in pool:
            if quota_open(cand) and angle_window_ok(cand.wall_angle_type):
                return cand, True, "SETTER_STAGGER_RELAXED"

        # Tier 3: keep quota hard cap; yield the angle sliding window, still stagger setters.
        for cand in pool:
            if quota_open(cand) and setter_ok(cand.setter_id):
                return cand, True, "SLIDING_WINDOW_RELAXED"

        # Tier 4: keep quota hard cap; yield both window and setter staggering.
        for cand in pool:
            if quota_open(cand):
                return cand, True, "SLIDING_WINDOW_AND_SETTER_RELAXED"

        # No quota headroom left: the per-angle hard cap forbids any further pick.
        return None, False, "EXHAUSTED"

    @staticmethod
    def _compute_max_streak(selected: list[DiversifiedRouteEntry]) -> int:
        best = 0
        cur = 0
        prev = None
        for entry in selected:
            if entry.wall_angle_type == prev:
                cur += 1
            else:
                prev = entry.wall_angle_type
                cur = 1
            if cur > best:
                best = cur
        return best

    @staticmethod
    def _compute_max_setter_streak(selected: list[DiversifiedRouteEntry]) -> int:
        best = 0
        cur = 0
        prev: str | None = None
        for entry in selected:
            if entry.setter_id and entry.setter_id == prev:
                cur += 1
            else:
                prev = entry.setter_id or None
                cur = 1
            if cur > best:
                best = cur
        return best

    @staticmethod
    def _count_window_violations(
        selected: list[DiversifiedRouteEntry],
        win_len: int,
        max_streak: int,
    ) -> int:
        violations = 0
        for idx in range(len(selected)):
            # Exactly win_len consecutive positions ending at idx (inclusive).
            window = selected[max(0, idx - win_len + 1) : idx + 1]
            counts = Counter(e.wall_angle_type for e in window)
            if counts.get(selected[idx].wall_angle_type, 0) > max_streak:
                violations += 1
        return violations
