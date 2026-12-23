"""Frozen InvisibleInk score helpers reused only for Non-DP controls."""
import math
import numpy as np

def calibration(epsilon=8.0, delta=1e-5, max_tokens=96, references=3, temperature=1.0):
    lo, hi = 0.0, 10.0
    for _ in range(200):
        c = (lo + hi) / 2
        rho = 2 * max_tokens * c * c / (references * references * temperature * temperature)
        eps = rho + 2 * math.sqrt(rho * math.log(1 / delta))
        if eps > epsilon: hi = c
        else: lo = c
    c = (lo + hi) / 2
    rho = 2 * max_tokens * c * c / (references * references * temperature * temperature)
    return {'epsilon': epsilon, 'delta': delta, 'max_tokens': max_tokens, 'references': references,
            'temperature': temperature, 'clip': c, 'rho': rho}

def support(public, topk, clip, references):
    threshold = np.partition(public, -topk)[-topk] - 2 * clip / references
    return public >= threshold

def scores(public, private, mode, clip):
    if mode == 'PUBLIC': return public.copy()
    assert mode == 'NONPRIVATE' and len(private) == 3
    return public + np.mean(np.stack(private) - public, axis=0)

def probabilities(values, mask, temperature):
    ids = np.flatnonzero(mask); logits = values[ids] / temperature
    logits -= logits.max(); p = np.exp(logits); p /= p.sum()
    return ids, p

def sample(ids, p, u):
    return int(ids[min(np.searchsorted(np.cumsum(p), u, side='right'), len(ids) - 1)])
