"""Zero-LLM 1D dynamic-programming internal Cue boundary sliding and pure timing helpers."""

from __future__ import annotations

import math
from typing import Any

from ..utils import count_spoken_syllables


def _min_shorten_syllables(allow_w: int) -> int:
    """Dynamic minimum syllable target for shortening so ultra-short slots (<1.5s) aren't forced to overflow."""
    if allow_w < 1100:
        return 2
    if allow_w < 1500:
        return 3
    return 5


def _sync_fit_rank(
    ms: int,
    base_w: int,
    allow_w: int,
    *,
    min_fill_ratio: float = 0.85,
    comfort_tempo: float = 1.08,
    max_tempo: float = 1.18,
) -> tuple[int, float]:
    """Unified post-rubberband sync fitness ranking (higher is strictly better)."""
    min_g = base_w * min_fill_ratio
    max_g = allow_w * comfort_tempo
    # Tier 5 (Gold): fits naturally or within comfort_tempo (<=1.08x), zero underflow/overflow
    if min_g <= ms <= max_g:
        return (5, -abs(ms - base_w * 0.95))
    # Tier 4 (Good slowdown): gentle 0.88x~0.96x rubberband lands cleanly >= 88% fill
    if base_w * 0.78 <= ms < min_g:
        return (4, float(ms))
    # Tier 3 (Good speedup): clean 1.08x~1.18x rubberband lands cleanly at 100% fill, zero overflow
    if max_g < ms <= allow_w * max_tempo:
        return (3, -float(ms))
    # Tier 2 (Mild underflow): close to 82% after 0.88x slowdown
    if base_w * 0.72 <= ms < base_w * 0.78:
        return (2, float(ms))
    # Tier 1 (Severe underflow): noticeable mouth-moving silence even after 0.88x slowdown
    if ms < base_w * 0.72:
        return (1, float(ms))
    # Tier 0 (Overflow): exceeds max_tempo
    return (0, -float(ms))


def _compute_cue_target_syl(
    st: dict[str, Any],
    direction: str,
    batch_round: int,
    *,
    voice_sps: float = 4.55,
    min_fill_ratio: float = 0.85,
    comfort_tempo: float = 1.08,
) -> int | None:
    """Compute desired spoken syllable budget for a Cue timing adjustment."""
    b_ms = st["best_ms"]
    base_w = st["base_window_ms"]
    allow_w = st["allowed_ms"]
    syl_now = count_spoken_syllables(st["best_zh"])
    raw_rate = syl_now / max(0.3, b_ms / 1000.0)
    init_syl = count_spoken_syllables(st["zh_initial"])

    if direction == "shorten":
        target_ms = allow_w * (0.95 if batch_round == 0 else 0.90)
        min_floor = _min_shorten_syllables(allow_w)
        rate_sps = max(4.1 * voice_sps / 4.55, min(5.4 * voice_sps / 4.55, raw_rate))
        raw_target = rate_sps * (target_ms / 1000.0)
        calc_syl = int(math.floor(raw_target)) if allow_w < 750 else int(round(raw_target))
        target_syl = max(min_floor, calc_syl)
        if target_syl >= syl_now:
            if syl_now > min_floor:
                step = 1 if syl_now <= 4 else 2
                target_syl = max(min_floor, syl_now - step)
            else:
                target_syl = syl_now
        return target_syl
    if direction == "expand":
        rate_cap = (5.6 if batch_round == 0 else 6.6) * voice_sps / 4.55
        target_ms = base_w * (0.90 if batch_round == 0 else 0.95)
        rate_sps = max(3.5, min(rate_cap, raw_rate))
        target_syl = max(syl_now + 2, int(round(rate_sps * (target_ms / 1000.0))))
        if st["init_ms"] > allow_w * comfort_tempo:
            cap_syl = max(syl_now + 2, init_syl - 1)
            target_syl = min(cap_syl, target_syl)
        else:
            win_upper = max(init_syl + 2, int(round(6.6 * (base_w * 0.98 / 1000.0))) + 2)
            ratio_cap = max(init_syl + 3, int(math.ceil(init_syl * 2.6)))
            max_exp = min(win_upper, max(int(math.floor(init_syl * 1.65)), ratio_cap))
            target_syl = min(max_exp, target_syl)
        return target_syl if target_syl > syl_now else None
    # "ok" or "coherence": keep natural target syllable count matching window
    if base_w * min_fill_ratio <= b_ms <= allow_w * comfort_tempo:
        return syl_now
    rate_sps = max(3.8, min(5.2, raw_rate))
    return max(_min_shorten_syllables(allow_w), int(round(rate_sps * (base_w * 0.94 / 1000.0))))


def _slide_group_boundaries(
    group_states: list[dict[str, Any]],
    max_slide_ms: int = 350,
    *,
    min_window_ms: int = 400,
    min_fill_ratio: float = 0.85,
    comfort_tempo: float = 1.08,
    min_tempo: float = 0.88,
    max_tempo: float = 1.18,
    step_ms: int = 10,
) -> list[int]:
    """Zero-LLM optimal internal boundary sliding within a sentence_id group.

    Invariants:
    - Outer group bounds `[group_start_ms, group_end_ms]` are strictly immutable.
    - Any boundary touching a `manual_override`/`locked` cue OR where `boundary_movable_after`
      is False stays fixed (`delta == 0`).
    - All slides are measured relative to original immutable coordinates (`orig_start_ms`, `orig_end_ms`)
      so repeated calls never drift cumulatively beyond `[-max_slide_ms, +max_slide_ms]`.
    """
    k = len(group_states)
    if k == 0:
        return []

    orig_starts: list[int] = []
    orig_ends: list[int] = []
    orig_bases: list[int] = []
    orig_allows: list[int] = []
    orig_slacks: list[int] = []
    best_ms_list: list[int] = []

    for st in group_states:
        s0 = int(st.setdefault("orig_start_ms", int(st["start_ms"])))
        e0 = int(st.setdefault("orig_end_ms", int(st["end_ms"])))
        b0 = int(st.setdefault("orig_base_window_ms", max(250, int(st.get("base_window_ms") or (e0 - s0)))))
        raw_allow = st.get("allowed_ms") if st.get("allowed_ms") is not None else st.get("allowed_window_ms")
        a0 = int(st.setdefault("orig_allowed_ms", max(b0, int(raw_allow or b0))))
        orig_starts.append(s0)
        orig_ends.append(e0)
        orig_bases.append(b0)
        orig_allows.append(a0)
        orig_slacks.append(max(0, a0 - b0))
        best_ms_list.append(max(1, int(st.get("best_ms") or b0)))

    def _apply_deltas(deltas: list[int]) -> list[int]:
        slid_out: list[int] = []
        for idx, st in enumerate(group_states):
            d_left = deltas[idx - 1] if idx > 0 else 0
            d_right = deltas[idx] if idx < k - 1 else 0
            new_s = orig_starts[idx] + d_left
            new_e = orig_ends[idx] + d_right
            new_base = max(1, new_e - new_s)
            if idx == k - 1:
                slack = orig_slacks[idx]
            else:
                # Internal gap (orig_starts[idx + 1] - orig_ends[idx]) is preserved because both shift by d_right
                slack = min(orig_slacks[idx], max(0, orig_starts[idx + 1] - orig_ends[idx]))
            new_allow = new_base + slack
            base_delta = new_base - orig_bases[idx]
            slid_ms = base_delta if base_delta != 0 else (new_s - orig_starts[idx])
            st["start_ms"] = new_s
            st["end_ms"] = new_e
            st["base_window_ms"] = new_base
            st["allowed_ms"] = new_allow
            st["allowed_window_ms"] = new_allow
            st["boundary_slid_ms"] = slid_ms
            slid_out.append(slid_ms)
        return slid_out

    if k == 1 or max_slide_ms <= 0:
        return _apply_deltas([0] * max(0, k - 1))

    movable_flags: list[bool] = []
    for b in range(k - 1):
        locked_l = bool(group_states[b].get("manual_override") or group_states[b].get("locked"))
        locked_r = bool(group_states[b + 1].get("manual_override") or group_states[b + 1].get("locked"))
        can_move = bool(group_states[b].get("boundary_movable_after", False)) and (not locked_l) and (not locked_r)
        movable_flags.append(can_move)

    if not any(movable_flags):
        return _apply_deltas([0] * (k - 1))

    # Avoid unnecessary boundary fidgeting if every cue is already cleanly in the natural sweet spot
    all_sweet = all(
        orig_bases[i] * 0.90 <= best_ms_list[i] <= orig_allows[i] * 1.00
        for i in range(k)
    )
    if all_sweet:
        return _apply_deltas([0] * (k - 1))

    step = max(5, int(step_ms))
    base_grid = sorted(set(range(-max_slide_ms, max_slide_ms + 1, step)) | {-max_slide_ms, 0, max_slide_ms})
    grids = [base_grid if movable_flags[b] else [0] for b in range(k - 1)]
    min_wins = [min(min_window_ms, orig_bases[i]) for i in range(k)]
    internal_slacks = [
        (orig_slacks[i] if i == k - 1 else min(orig_slacks[i], max(0, orig_starts[i + 1] - orig_ends[i])))
        for i in range(k)
    ]

    def _cue_cost(t_ms: int, b_w: int, a_w: int) -> float:
        t = float(max(1, t_ms))
        b = float(max(1, b_w))
        a = float(max(b_w, a_w))
        if t > a:
            r = min(t / a, max_tempo)
            d = t / r
        elif t < b * 0.88:
            target_slow = min(a, b * 0.93)
            r = max(min_tempo, min(0.99, t / max(1.0, target_slow)))
            d = t / r
        else:
            r = 1.0
            d = t
        fill = d / b
        cost = 0.0
        if t > a * max_tempo:
            cost += 10000.0 * (t / a - max_tempo) + 500.0
        elif t > a * comfort_tempo:
            cost += 400.0 * (t / a - comfort_tempo) + 20.0
        if fill < 0.82 and (b - d) > 500.0:
            cost += 4000.0 * (0.82 - fill) + 200.0
        elif t < b * min_fill_ratio and (b - t) >= 420.0:
            cost += 250.0 * (min_fill_ratio - t / b) + 10.0
        cost += 25.0 * (math.log(max(r, 0.5)) ** 2) + 15.0 * (math.log(t / (b * 0.96)) ** 2)
        return cost

    def _reg(d_val: int) -> float:
        return 0.02 * ((d_val / float(max_slide_ms)) ** 2)

    INF = float("inf")
    dp: list[list[float]] = []
    back: list[list[int]] = []

    # Boundary 0 (determines cue 0's end; cue 0's start is immutable)
    dp0: list[float] = []
    for d0 in grids[0]:
        new_base0 = (orig_ends[0] + d0) - orig_starts[0]
        if new_base0 < min_wins[0]:
            dp0.append(INF)
        else:
            dp0.append(_cue_cost(best_ms_list[0], new_base0, new_base0 + internal_slacks[0]) + _reg(d0))
    dp.append(dp0)
    back.append([-1] * len(grids[0]))

    # Intermediate boundaries b = 1 .. k - 2 (each transition evaluates cue b)
    for b in range(1, k - 1):
        prev_grid = grids[b - 1]
        cur_grid = grids[b]
        prev_dp = dp[b - 1]
        cur_dp = [INF] * len(cur_grid)
        cur_bk = [-1] * len(cur_grid)
        for j, d_cur in enumerate(cur_grid):
            reg_c = _reg(d_cur)
            best_val = INF
            best_p = -1
            end_b = orig_ends[b] + d_cur
            for p_idx, d_prev in enumerate(prev_grid):
                pv = prev_dp[p_idx]
                if pv == INF:
                    continue
                new_base_b = end_b - (orig_starts[b] + d_prev)
                if new_base_b < min_wins[b]:
                    continue
                val = pv + _cue_cost(best_ms_list[b], new_base_b, new_base_b + internal_slacks[b]) + reg_c
                if val < best_val:
                    best_val = val
                    best_p = p_idx
            cur_dp[j] = best_val
            cur_bk[j] = best_p
        dp.append(cur_dp)
        back.append(cur_bk)

    # Final cue k - 1 (its end is immutable; start shifted by d_{k-2})
    last_grid = grids[k - 2]
    last_dp = dp[k - 2]
    best_total = INF
    best_last_idx = -1
    for j, d_last in enumerate(last_grid):
        pv = last_dp[j]
        if pv == INF:
            continue
        new_base_last = orig_ends[k - 1] - (orig_starts[k - 1] + d_last)
        if new_base_last < min_wins[k - 1]:
            continue
        tot = pv + _cue_cost(best_ms_list[k - 1], new_base_last, new_base_last + internal_slacks[k - 1])
        if tot < best_total:
            best_total = tot
            best_last_idx = j

    if best_last_idx < 0:
        return _apply_deltas([0] * (k - 1))

    chosen_deltas = [0] * (k - 1)
    cur_idx = best_last_idx
    for b in range(k - 2, -1, -1):
        chosen_deltas[b] = grids[b][cur_idx]
        cur_idx = back[b][cur_idx]

    return _apply_deltas(chosen_deltas)


slide_group_boundaries = _slide_group_boundaries

__all__ = [
    "_slide_group_boundaries",
    "slide_group_boundaries",
    "_min_shorten_syllables",
    "_sync_fit_rank",
    "_compute_cue_target_syl",
]
