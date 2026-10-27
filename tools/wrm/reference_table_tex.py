"""LaTeX table of the reference returns (reference_returns.py jsonl) for the paper appendix.

    python reference_table_tex.py <ref.jsonl> <out.tex>
"""
import collections
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1])]
T = collections.defaultdict(dict)
for d in rows:
    T[(d["task"], d["policy"])][d["level"]] = d
names = {0: "1. Main", 1: "2. Own Reward", 2: "3. Team Reward"}
policies = [("noop", "zero action"), ("random", "random"), ("rule", "rule-based")]
out = [
    r"\begin{table}[h!]",
    r"  \caption{Wildfire Resource Management reference returns by terrain elevation level (seed 1234, eight "
    r"episodes, mean over agents; in brackets the share of all resources stationed at towers that see fire, in "
    r"percent, mean over steps with fire). Standard deviations of the rule-based return over agent-episodes: "
    r"4--12. All policies see the same worlds: the agents do not change the fire.}",
    r"  \label{wrm-reference-returns}",
    r"  \centering",
    r"  \scriptsize",
    r"  \setlength{\tabcolsep}{3pt}",
    r"  \begin{tabular}{l l r r r r r}",
    r"    \toprule",
    r"    Task & Policy & 1 & 2 & 3 & 4 & 5 \\",
    r"    \midrule",
]
for t in range(3):
    for k, (p, label) in enumerate(policies):
        cells = " & ".join(f"{T[(t, p)][l]['return']:.1f} [{T[(t, p)][l]['Resources at Threat']:.0f}]" for l in range(1, 6))
        out.append(f"    {names[t] if k == 0 else ''} & {label} & {cells} \\\\")
    out.append(r"    \midrule" if t < 2 else r"    \bottomrule")
out += [r"  \end{tabular}", r"\end{table}"]
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print("\n".join(out))
