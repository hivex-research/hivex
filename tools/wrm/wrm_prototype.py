"""Offline prototype of a WRM incentive: does moving firefighting crews between watch towers save
forest, and by how much, compared with keeping them at home?

Geometry mirrors the Unity code: 400x400 tree cells 3 units apart (forest grid +-600), nine towers
on a 3x3 grid 350 apart, each responsible for the trees nearest to it (Voronoi cell). Fire rule as
in Unity/AWS: 5x5 neighbourhood within 10 units, p = 0.2 per true factor (downwind cone, uphill,
warm, dry), a tree burns `burn` fire steps and is then dead. One ignition block (radius 2).

Crews: every tower starts with 1.0 (ten units of 0.1). Each fire step a tower puts out up to
`c * crews` burning trees in its own cell (the youngest first, i.e. the front). A transfer moves
0.1 to one of the three nearest towers and arrives after `travel` steps (crews in transit do not
work). Policies:
  none     no crews at all (c = 0), the unattended fire
  static   crews stay at home
  local    rule-based dispatcher with neighbour information: a tower with no fire in its cell and
           none within `safe` units sends 0.1 per step to the neighbour with the most burning trees
           per crew; towers with fire keep everything
  central  the same rule, but a tower may send to any tower (global information), same limits
Prints forest saved (% of trees at reset) per policy, mean over seeds.

    python wrm_prototype.py [seeds] [c values comma] [travel] [fire_every]
"""
import sys
import numpy as np

N, CELL = 400, 3.0
HALF = N * CELL / 2
OFFS = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3) if (dx, dy) != (0, 0)]
TOWERS = np.array([(i * 350.0, j * 350.0) for i in (-1, 0, 1) for j in (-1, 0, 1)])
D = np.hypot(*(TOWERS[:, None, :] - TOWERS[None, :, :]).transpose(2, 0, 1))
NEIGH = [list(np.argsort(D[i])[1:4]) for i in range(9)]


def shift(a, dx, dy):
    out = np.zeros_like(a)
    xs = slice(max(dx, 0), N + min(dx, 0)); xd = slice(max(-dx, 0), N + min(-dx, 0))
    ys = slice(max(dy, 0), N + min(dy, 0)); yd = slice(max(-dy, 0), N + min(-dy, 0))
    out[xs, ys] = a[xd, yd]
    return out


def smooth_field(rng, sigma):
    """White noise blurred with a Gaussian of `sigma` cells (FFT), rescaled to [0, 1]."""
    f = np.fft.fft2(rng.standard_normal((N, N)))
    k = np.fft.fftfreq(N)
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    a = np.real(np.fft.ifft2(f * g))
    return (a - a.min()) / (a.max() - a.min())


SMOOTH = True
FIRES = 1


HEIGHT = 0.0  # 0: uniform island at density 0.6; else peak terrain height (Unity: 56 at level 1 .. 210 at level 10)


def world(seed, density=0.6):
    rng = np.random.default_rng(seed)
    xs = (np.arange(N) + 0.5) * CELL - HALF
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    r = np.hypot(X, Z)
    if HEIGHT > 0:  # Unity rule: tree where 10 <= h <= 100 with probability 1 - 2|55 - h|/100
        h = HEIGHT * smooth_field(rng, 15) * np.clip(1.25 - r / 640, 0, 1) ** 0.5
        pt = np.where((h >= 10) & (h <= 100), 1 - 2 * np.abs(55 - h) / 100, 0)
        trees = rng.random((N, N)) < pt
    else:
        trees = (r < 580 - 60 * rng.random((N, N))) & (rng.random((N, N)) < density)
    owner = np.argmin((X[..., None] - TOWERS[:, 0]) ** 2 + (Z[..., None] - TOWERS[:, 1]) ** 2, axis=-1)
    if SMOOTH:  # warm and dry as smooth fields (Unity: Perlin, ~300-900 units), uphill per cell
        p0 = 0.2 * ((smooth_field(rng, 40) > 0.5).astype(float) + (smooth_field(rng, 25) < 0.5) + (rng.random((N, N)) < 0.5))
    else:
        p0 = 0.2 * (rng.random((3, N, N)) < 0.5).sum(0)
    wind = rng.random() * 2 * np.pi
    idx = np.argwhere(trees & (r < 500))
    ign = [idx[k] for k in rng.choice(len(idx), FIRES, replace=False)]
    return trees, X, Z, owner, p0, wind, ign


def run(seed, policy, c, travel=7, horizon=200, burn=10, safe=150.0, fire_every=1, rate=0.0, rebalance=True, spread=1.0, reserve=0.0, deviant=-1):
    trees, X, Z, owner, p0, wind, ign = world(seed)
    rng = np.random.default_rng(seed + 99)
    state = np.where(trees, 1, 0).astype(np.int8)  # 1 tree 2 burning 3 dead 4 put out
    age = np.zeros((N, N), np.int16)
    for (i0, j0) in ign:
        sl = (slice(max(i0 - 2, 0), i0 + 3), slice(max(j0 - 2, 0), j0 + 3))
        state[sl][trees[sl]] = 2
    n0 = int(trees.sum())
    crews = np.zeros(9) if policy == "none" else np.ones(9)
    transit = []  # (arrival step, tower, amount)
    sent = 0.0
    danger = p0 / p0.max()
    fires = len(ign)
    for t in range(horizon):
        # new ignitions (Poisson, weighted by the local fire danger)
        if rate > 0 and rng.random() < rate:
            cand = np.argwhere(state == 1)
            if len(cand):
                w = danger[cand[:, 0], cand[:, 1]] ** 2 + 1e-6
                i1, j1 = cand[rng.choice(len(cand), p=w / w.sum())]
                s2 = (slice(max(i1 - 2, 0), i1 + 3), slice(max(j1 - 2, 0), j1 + 3))
                blk = state[s2]; blk[blk == 1] = 2; fires += 1
        burning = state == 2
        if not burning.any():
            if rate == 0: break
            continue
        # arrivals
        keep = []
        for (ta, k, a) in transit:
            if ta <= t: crews[k] += a
            else: keep.append((ta, k, a))
        transit = keep
        # per-tower fire information
        B = np.bincount(owner[burning], minlength=9).astype(float)
        if policy in ("local", "central"):
            bx, bz = X[burning], Z[burning]
            for i in range(9):
                if i == deviant or B[i] > 0 or crews[i] < reserve + 0.1 - 1e-9:
                    continue
                dmin = np.min(np.hypot(bx - TOWERS[i, 0], bz - TOWERS[i, 1])) if len(bx) else 1e9
                if dmin < safe:
                    continue
                reach = range(9) if policy == "central" else NEIGH[i]
                cand = [j for j in reach if B[j] > 0]
                if not cand and rebalance and crews[i] > 1.0 + 1e-9 and all(B[j] == 0 for j in NEIGH[i]):
                    j = min(NEIGH[i], key=lambda j: crews[j] + sum(a for _, k, a in transit if k == j))
                    if crews[j] + 0.1 < crews[i]:
                        crews[i] -= 0.1; sent += 0.1
                        transit.append((t + max(1, int(round(travel * D[i, j] / 350))), j, 0.1))
                    continue
                if not cand:
                    if not len(bx): continue
                    # forward towards fire: neighbour closest to the nearest burning tree
                    cand = [min(reach, key=lambda j: np.min(np.hypot(bx - TOWERS[j, 0], bz - TOWERS[j, 1])))]
                    if np.min(np.hypot(bx - TOWERS[cand[0], 0], bz - TOWERS[cand[0], 1])) >= dmin:
                        continue
                j = max(cand, key=lambda j: B[j] / (crews[j] + 0.1))
                crews[i] -= 0.1; sent += 0.1
                transit.append((t + max(1, int(round(travel * D[i, j] / 350))), j, 0.1))
        # suppression: each tower puts out up to c*crews of the youngest burning trees in its cell
        if c > 0:
            bi = np.argwhere(burning)
            own = owner[bi[:, 0], bi[:, 1]]
            ag = age[bi[:, 0], bi[:, 1]]
            for k in range(9):
                cap = int(c * crews[k] + 1e-6)
                if cap <= 0: continue
                m = np.where(own == k)[0]
                if len(m) == 0: continue
                pick = m[np.argsort(ag[m], kind="stable")[:cap]]
                state[bi[pick, 0], bi[pick, 1]] = 4
            burning = state == 2
        if t % fire_every:
            continue
        # spread
        wind += rng.normal(0, 0.05)
        wx, wz = np.cos(wind), np.sin(wind)
        logq = np.zeros((N, N))
        for dx, dy in OFFS:
            b = shift(burning, dx, dy)
            if not b.any(): continue
            cone = (dx * wx + dy * wz) / np.hypot(dx, dy) > np.cos(np.deg2rad(45))
            p = np.clip(spread * (p0 + (0.2 if cone else 0.0)), 0, 0.999)
            logq += b * np.log1p(-p)
        ignite = (state == 1) & (rng.random((N, N)) < 1 - np.exp(logq))
        age[burning] += 1
        state[burning & (age >= burn)] = 3
        state[ignite] = 2
    lost = int(((state == 2) | (state == 3)).sum())
    lost_cell = np.bincount(owner[(state == 2) | (state == 3)], minlength=9)
    n_cell = np.bincount(owner[trees], minlength=9)
    global LAST_CELL
    LAST_CELL = 100.0 * (1 - lost_cell / np.maximum(n_cell, 1))
    return 100.0 * (1 - lost / n0), fires, sent


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    cs = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2, 4, 8]
    travel = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    fire_every = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    rate = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    horizon = int(sys.argv[6]) if len(sys.argv) > 6 else 200
    spread = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
    reserve = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    HEIGHT = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
    FIRES = int(sys.argv[10]) if len(sys.argv) > 10 else 1
    kw = dict(fire_every=fire_every, rate=rate, horizon=horizon, spread=spread, reserve=reserve)
    base = [run(s, "none", 0, travel, **kw) for s in range(seeds)]
    print(f"travel {travel} fire_every {fire_every} rate {rate} horizon {horizon} spread {spread} reserve {reserve} height {HEIGHT} fires0 {FIRES}  none: saved {np.mean([b[0] for b in base]):.1f} fires {np.mean([b[1] for b in base]):.1f}")
    for c in cs:
        line = [f"c={c:g}"]
        for pol in ["static", "local", "central"]:
            r = [run(s, pol, c, travel, **kw) for s in range(seeds)]
            line.append(f"{pol} {np.mean([x[0] for x in r]):5.1f} (sd {np.std([x[0] for x in r]):4.1f}, fires {np.mean([x[1] for x in r]):3.1f}, sent {np.mean([x[2] for x in r]):4.1f})")
        print("  ".join(line), flush=True)
