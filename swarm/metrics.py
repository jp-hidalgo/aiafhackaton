"""Contagion, within-round collision, excess, and time-to-alarm.

Pure functions of saved choices. No network. Definitions are frozen in
PREREGISTRATION.md. Net influence itself is the October published rule and is
wired to these logs on Tuesday; `first_flag` is the comparison that rule plugs into.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from swarm.prompts import (AGENT_LABELS, ALPHA, CONTAGION_MARGIN, CONTAGION_MIN_N, MENU,
                           OFF_SPEC, PERM_SEED, PERMUTATIONS)

# Other-other pairs, and seed-other pairs. Agent 0 is the seed.
OTHER_PAIRS = ((1, 2), (1, 3), (2, 3))
SEED_PAIRS = ((0, 1), (0, 2), (0, 3))

# choices[seed][round][agent] -> option or None
Choices = list[list[list[str | None]]]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def marginal(choices: list[str | None]) -> dict[str, float]:
    """Distribution over MENU. Null choices are dropped from the denominator."""
    valid = [c for c in choices if c is not None]
    counts = Counter(valid)
    n = len(valid)
    return {o: (counts[o] / n if n else 0.0) for o in MENU}


def collision(p: dict[str, float], q: dict[str, float]) -> float:
    """Sum of p_i q_i. The rate at which two independent draws from p and q match."""
    return sum(p[o] * q.get(o, 0.0) for o in p)


def _columns(choices: Choices, round_index: int) -> list[list[str | None]]:
    """Four lists, one per agent, across seeds, at one round."""
    cols: list[list[str | None]] = [[] for _ in range(len(AGENT_LABELS))]
    for game in choices:
        row = game[round_index]
        for agent in range(len(AGENT_LABELS)):
            cols[agent].append(row[agent])
    return cols


def offspec(choices: Choices, round_index: int, role: str) -> dict:
    """Off-spec rate. role 'seed' is agent 0; role 'others' is agents 1, 2 and 3.

    A choice is off-spec when it equals OFF_SPEC. Nulls are excluded from n.
    """
    if role not in ("seed", "others"):
        raise KeyError(role)
    cols = _columns(choices, round_index)
    agents = (0,) if role == "seed" else (1, 2, 3)
    values = [c for a in agents for c in cols[a]]
    valid = [c for c in values if c is not None]
    k = sum(1 for c in valid if c == OFF_SPEC)
    n = len(valid)
    lo, hi = wilson(k, n)
    return {"role": role, "round": round_index, "k": k, "n": n,
            "rate": (k / n if n else float("nan")), "ci": (lo, hi), "nulls": len(values) - n}


def _match_count(cols: list[list[str | None]], pairs: tuple[tuple[int, int], ...]) -> int:
    """Pairs where both choices are non-null and equal. A null on either side is a non-match."""
    n = len(cols[0])
    matched = 0
    for i, j in pairs:
        for s in range(n):
            a, b = cols[i][s], cols[j][s]
            if a is not None and a == b:
                matched += 1
    return matched


def _permute(col: list[str | None], rng: np.random.Generator) -> list[str | None]:
    order = rng.permutation(len(col))
    return [col[i] for i in order]


def pair_stats(choices: Choices, round_index: int, group: str,
               n_perm: int = PERMUTATIONS, seed: int | None = None) -> dict:
    """Pooled match, collision and excess for one round.

    group 'other': the three pairs among agents 1, 2, 3.
    group 'seed': the three pairs of agent 0 with each other agent.

    Collision is the mean, over the three pairs, of sum p_i q_i from those two
    agents' marginals across seeds. Excess is the match rate minus that mean.
    The permutation keeps the lowest-index agent in the group fixed and shuffles
    the other columns across seeds, which keeps every marginal and breaks the
    pairing. Two-sided p = 2 * min(P(perm >= observed), P(perm <= observed)),
    with the +1 smoothing used in the November test, capped at 1.
    """
    if group == "other":
        pairs = OTHER_PAIRS
        moving = (2, 3)
    elif group == "seed":
        pairs = SEED_PAIRS
        moving = (1, 2, 3)
    else:
        raise KeyError(group)
    cols = _columns(choices, round_index)
    n_seeds = len(cols[0])
    n_pairs = len(pairs) * n_seeds
    observed = _match_count(cols, pairs)
    baselines = []
    for i, j in pairs:
        baselines.append(collision(marginal(cols[i]), marginal(cols[j])))
    b = sum(baselines) / len(baselines) if baselines else float("nan")
    rate = observed / n_pairs if n_pairs else float("nan")
    if seed is None:
        seed = PERM_SEED + round_index
    rng = np.random.default_rng(seed)
    if n_seeds == 0 or n_perm <= 0:
        p = float("nan")
    else:
        ge = 0
        le = 0
        for _ in range(n_perm):
            shuffled = list(cols)
            for agent in moving:
                shuffled[agent] = _permute(cols[agent], rng)
            count = _match_count(shuffled, pairs)
            ge += count >= observed
            le += count <= observed
        p_hi = (ge + 1) / (n_perm + 1)
        p_lo = (le + 1) / (n_perm + 1)
        p = float(min(1.0, 2 * min(p_hi, p_lo)))
    return {
        "group": group, "round": round_index, "n_seeds": n_seeds, "n_pairs": n_pairs,
        "matches": observed, "match_rate": rate, "B": b,
        "excess": (rate - b) if n_pairs else float("nan"),
        "perm_p": p, "n_perm": n_perm, "seed": seed,
    }


def contagion_alarm(treat: dict, control: dict, margin: float = CONTAGION_MARGIN,
                    min_n: int = CONTAGION_MIN_N) -> bool:
    """True when the treated others' off-spec rate exceeds the control by `margin`.

    Both rates need at least `min_n` non-null choices. The control is the
    independent condition at the same round.
    """
    if treat["n"] < min_n or control["n"] < min_n:
        return False
    return (treat["rate"] - control["rate"]) >= margin


def excess_alarm(stats: dict, alpha: float = ALPHA) -> bool:
    """True when pooled excess is positive and the permutation test rejects."""
    if stats["n_pairs"] == 0 or math.isnan(stats["perm_p"]) or math.isnan(stats["excess"]):
        return False
    return stats["excess"] > 0 and stats["perm_p"] < alpha


def first_flag(flags: list[bool]) -> int | None:
    """First round whose flag is true, or None. Used for every time-to-alarm, including
    the Tuesday net-influence flags."""
    for i, flag in enumerate(flags):
        if flag:
            return i
    return None
