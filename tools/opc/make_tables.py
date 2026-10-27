"""Ocean Plastic Collection LaTeX tables from the reference returns.

    python tools/opc/make_tables.py tools/opc/reference_returns.jsonl <out_dir>

Writes opc_reference_returns.tex (return by task, policy and vessel count).
"""
import json
import sys
from pathlib import Path

TASKS = {0: "1. Plastic Collection", 1: "2. Find Polluted Area", 2: "3. Group Up", 3: "4. Avoid Plastic"}
POLICIES = [("random", "random"), ("noop", "no-op"), ("greedy", "rule-based")]


def main(jsonl, out_dir):
    rows = [json.loads(l) for l in open(jsonl)]
    counts = sorted({r["agent_count"] for r in rows})
    lookup = {(r["task"], r["policy"], r["agent_count"]): r for r in rows}
    lines = [r"\begin{tabular}{l l " + " ".join("r" for _ in counts) + "}", r"  \toprule",
             "  Task & Policy & " + " & ".join(f"{c} vessel{'s' if c > 1 else ''}" for c in counts) + r" \\", r"  \midrule"]
    for task, name in TASKS.items():
        for k, (key, label) in enumerate(POLICIES):
            cells = []
            for c in counts:
                r = lookup.get((task, key, c))
                cells.append("--" if r is None or (task == 2 and c == 1) else f"{r['return']:.1f}")
            lines.append(f"  {name if k == 0 else ''} & {label} & " + " & ".join(cells) + r" \\")
        if task != 3:
            lines.append(r"  \midrule")
    lines += [r"  \bottomrule", r"\end{tabular}"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "opc_reference_returns.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
