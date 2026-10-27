"""Best-response check: one tower keeps its crews (static) while the others dispatch (local rule).
Compares that tower's own-cell forest saved, and the team's, with all towers dispatching.
    python best_response.py <height> <c> <seeds>"""
import sys, numpy as np, wrm_prototype as w
H, c, seeds = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
w.HEIGHT = H
rows = []
for s in range(seeds):
    team, _, _ = w.run(s, "local", c, 5, horizon=300); cell = w.LAST_CELL.copy()
    for d in range(9):
        t2, _, _ = w.run(s, "local", c, 5, horizon=300, deviant=d)
        rows.append((s, d, cell[d], w.LAST_CELL[d], team, t2))
r = np.array(rows)
print(f"height {H} c {c}: own cell saved, follow {r[:,2].mean():.1f} vs keep {r[:,3].mean():.1f}; team follow {r[:,4].mean():.1f} vs one keeps {r[:,5].mean():.1f}")
gain = r[:, 3] - r[:, 2]
print(f"  deviation gains own cell in {np.mean(gain > 0.5)*100:.0f}% of (seed, tower), loses in {np.mean(gain < -0.5)*100:.0f}%; mean own gain {gain.mean():+.1f}, team change {np.mean(r[:,5]-r[:,4]):+.1f}")
