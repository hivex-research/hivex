"""Offline prototype of the reward-only WRM game (user decision 2026-10-26: resources stay reward-only).

The fire comes from wrm_prototype (unattended, the agents cannot change it). Per tower k and step:
threat_k = clip(1 - d_k / R, 0, 1) x (1 if the fire approaches else `recede`), d_k the distance to
the nearest burning tree. Each agent i owns 1.0, allocated in 0.1 steps to itself and its three
nearest towers (a_ik); support s_k = sum_i a_ik. Demand d_k = demand x threat_k.

Value at tower k: v_k = threat_k x min(s_k, d_k) (capped) or threat_k x s_k (linear, the old game).
Team reward per step: sum_k v_k / best, best = the value of the best allocation without reach or
rate limits (fill the highest-threat towers first). Own reward of agent i: its proportional share
sum_k a_ik / s_k x v_k, normalised by the same best / 9.

Policies (all limited to 0.1 per branch and step, reach = self + 3 nearest):
  noop, random,
  selfish   each step moves 0.1 to the reachable tower with the highest marginal OWN reward
  team      each step moves 0.1 to the reachable tower with the highest marginal TEAM reward
            (take back from towers where it adds nothing)
  greedy    rule-based: unmet demand first (d_k - s_k), take back where s_k > d_k
Prints the team return (100 x mean team reward) and the mean own return per policy.

    python alloc_prototype.py [seeds] [demand] [capped 0/1] [R]
"""
import sys
import numpy as np
import wrm_prototype as w

T, RECEDE = 200, 0.5


def threat_series(seed, R):
    """Unattended fire from wrm_prototype; per step the nearest-burning distance per tower."""
    trees, X, Z, owner, p0, wind, ign = w.world(seed)
    rng = np.random.default_rng(seed + 99)
    state = np.where(trees, 1, 0).astype(np.int8); age = np.zeros(trees.shape, np.int16)
    for (i0, j0) in ign:
        state[max(i0 - 2, 0):i0 + 3, max(j0 - 2, 0):j0 + 3][trees[max(i0 - 2, 0):i0 + 3, max(j0 - 2, 0):j0 + 3]] = 2
    out, prev = [], np.full(9, np.inf)
    for t in range(T):
        burning = state == 2
        if not burning.any():  # re-ignite elsewhere so the game never idles
            cand = np.argwhere(state == 1); i1, j1 = cand[rng.integers(len(cand))]
            state[max(i1 - 2, 0):i1 + 3, max(j1 - 2, 0):j1 + 3][state[max(i1 - 2, 0):i1 + 3, max(j1 - 2, 0):j1 + 3] == 1] = 2
            burning = state == 2
        bx, bz = X[burning], Z[burning]
        d = np.array([np.min(np.hypot(bx - tx, bz - tz)) for tx, tz in w.TOWERS])
        thr = np.clip(1 - d / R, 0, 1) * np.where(d <= prev, 1.0, RECEDE)
        prev = d; out.append(thr)
        wind += rng.normal(0, 0.05); wx, wz = np.cos(wind), np.sin(wind)
        logq = np.zeros(trees.shape)
        for dx, dy in w.OFFS:
            b = w.shift(burning, dx, dy)
            if not b.any(): continue
            cone = (dx * wx + dy * wz) / np.hypot(dx, dy) > np.cos(np.deg2rad(45))
            logq += b * np.log1p(-np.clip(p0 + (0.2 if cone else 0.0), 0, 0.999))
        ignite = (state == 1) & (rng.random(trees.shape) < 1 - np.exp(logq))
        age[burning] += 1; state[burning & (age >= 10)] = 3; state[ignite] = 2
    return np.array(out)


MODE = "linear"  # linear | capped | bilinear (the old code: own_i = sum_k threat_k x s_k x a_ik)


def values(thr, A, demand, capped):
    s = A.sum(0)
    if MODE == "bilinear":
        return thr * s * s, s
    v = thr * (np.minimum(s, demand * thr) if capped else s)
    return v, s


def best_value(thr, demand, capped):
    if MODE == "bilinear":
        return 81 * thr.max()  # everything on the most threatened tower (ignores reach)
    if not capped:
        return 9 * thr.max()
    left, tot = 9.0, 0.0
    for k in np.argsort(-thr):
        x = min(left, demand * thr[k]); tot += thr[k] * x; left -= x
    return tot


def own_rewards(thr, A, demand, capped):
    if MODE == "bilinear":
        s = A.sum(0)
        return (A * (thr * s)[None, :]).sum(1)
    v, s = values(thr, A, demand, capped)
    share = np.where(s > 0, A / np.maximum(s, 1e-9), 0)
    return (share * v).sum(1)


def run(seed, policy, demand, capped, R):
    thr_t = threat_series(seed, R)
    rng = np.random.default_rng(seed + 7)
    reach = [[i] + list(w.NEIGH[i]) for i in range(9)]
    A = np.zeros((9, 9))  # A[i, k]: agent i's allocation at tower k
    team, own = [], []
    for thr in thr_t:
        best = best_value(thr, demand, capped)
        for i in rng.permutation(9):
            stock = 1.0 - A[i].sum()
            if policy == "random":
                for k in reach[i]:
                    a = rng.integers(3)
                    if a == 1 and stock >= 0.1 - 1e-9: A[i, k] += 0.1; stock -= 0.1
                    elif a == 2 and A[i, k] >= 0.1 - 1e-9: A[i, k] -= 0.1; stock += 0.1
            elif policy in ("selfish", "team", "greedy"):
                def score(B):
                    if policy == "selfish": return own_rewards(thr, B, demand, capped)[i]
                    return values(thr, B, demand, capped)[0].sum()
                if policy == "greedy":
                    s = A.sum(0); gap = demand * thr - s if capped else (thr * (s + 1) if MODE == "bilinear" else thr)
                    over = [k for k in reach[i] if A[i, k] >= 0.1 - 1e-9 and (gap[k] < -0.05 if capped else thr[k] < max(thr[reach[i]]))]
                    if over: A[i, over[0]] -= 0.1; stock += 0.1
                    k = max(reach[i], key=lambda k: gap[k])
                    if stock >= 0.1 - 1e-9 and gap[k] > 0: A[i, k] += 0.1
                    continue
                base = score(A); moves = []
                for k in reach[i]:  # add 0.1 from stock, or move 0.1 from tower m to k
                    for m in [None] + reach[i]:
                        if m == k: continue
                        if m is None and stock < 0.1 - 1e-9: continue
                        if m is not None and A[i, m] < 0.1 - 1e-9: continue
                        B = A.copy(); B[i, k] += 0.1
                        if m is not None: B[i, m] -= 0.1
                        moves.append((score(B) - base, k, m))
                g, k, m = max(moves, key=lambda x: x[0])
                if g > 1e-9:
                    A[i, k] += 0.1
                    if m is not None: A[i, m] -= 0.1
        v, _ = values(thr, A, demand, capped)
        team.append(v.sum() / best if best > 0 else 1.0)
        own.append(own_rewards(thr, A, demand, capped).mean() * 9 / best if best > 0 else 1.0)
    return 100 * np.mean(team), 100 * np.mean(own)


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    demand = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    capped = bool(int(sys.argv[3])) if len(sys.argv) > 3 else True
    R = float(sys.argv[4]) if len(sys.argv) > 4 else 500.0
    MODE = sys.argv[5] if len(sys.argv) > 5 else ("capped" if capped else "linear")
    w.HEIGHT = 120.0
    print(f"mode {MODE} demand {demand} R {R}")
    for pol in ["noop", "random", "greedy", "selfish", "team"]:
        r = np.array([run(s, pol, demand, capped, R) for s in range(seeds)])
        print(f"  {pol:8s} team return {r[:, 0].mean():5.1f} (sd {r[:, 0].std():4.1f})  own return {r[:, 1].mean():5.1f}", flush=True)
