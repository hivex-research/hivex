"""Print a reference-return table from a reference_returns jsonl: rows task x policy, columns levels."""
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
key = sys.argv[2] if len(sys.argv) > 2 else "return"
T = collections.defaultdict(dict)
for d in rows:
    T[(d["task"], d["policy"])][d["level"]] = d
for (t, p) in sorted(T):
    cells = []
    for l in range(1, 6):
        d = T[(t, p)].get(l)
        cells.append(f"{d[key]:6.1f}" + (f" ({d['return_sd']:4.1f})" if key == "return" else "") if d else "   -  ")
    print(t, p.ljust(6), " ".join(cells))
