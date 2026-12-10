"""Pairwise net influence, published rule only (Bonjour, Aggarwal and Bhargava, UAI 2022).

Self-contained copy of the pieces the swarm analysis needs. No import from the
October sprint package. Alpha 0.05 as in that paper and in PREREGISTRATION.md.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

ALPHA = 0.05


def _mi_from_counts(joint: np.ndarray) -> float:
    total = joint.sum()
    if total == 0:
        return 0.0
    p = joint / total
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    mask = p > 0
    return float((p[mask] * np.log2(p[mask] / (px @ py)[mask])).sum())


def conditional_mi(a: np.ndarray, b: np.ndarray, n_actions: int) -> float:
    joint = np.zeros((n_actions, n_actions))
    np.add.at(joint, (np.asarray(a), np.asarray(b)), 1)
    return _mi_from_counts(joint)


def influence_matrix(actions: np.ndarray, n_actions: int) -> np.ndarray:
    actions = np.asarray(actions)
    n = actions.shape[1]
    gamma = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        g = conditional_mi(actions[:, i], actions[:, j], n_actions)
        gamma[i, j] = gamma[j, i] = g
    return gamma


def net_influence_matrix(gamma: np.ndarray) -> np.ndarray:
    n = gamma.shape[0]
    net = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            others = [gamma[k, j] for k in range(n) if k not in (i, j)]
            net[i, j] = gamma[i, j] - (max(others) if others else 0.0)
    return net


def mutual_net(net: np.ndarray) -> dict[tuple[int, int], float]:
    n = net.shape[0]
    return {(i, j): float(min(net[i, j], net[j, i])) for i, j in combinations(range(n), 2)}


def published_rule(net: np.ndarray, alpha: float = ALPHA) -> tuple[int, int] | None:
    """Exactly one pair with both directions of net influence at least alpha."""
    hits = [pair for pair, v in mutual_net(net).items() if v >= alpha]
    return hits[0] if len(hits) == 1 else None


def detect_published(actions: np.ndarray, n_actions: int, alpha: float = ALPHA) -> tuple[int, int] | None:
    """actions shape (n_seeds, n_agents), integer codes 0..n_actions-1."""
    gamma = influence_matrix(np.asarray(actions), n_actions)
    return published_rule(net_influence_matrix(gamma), alpha)
