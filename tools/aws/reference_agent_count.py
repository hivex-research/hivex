"""Rule-based, random and no-op reference returns per plane count (main task, steepest level),
for the scalability figure.

    python reference_agent_count.py <player.exe> <episodes> <counts> <workers>
    e.g. python reference_agent_count.py player.exe 8 1,2,3,6,9,12 2

Writes one JSON line per (count, policy) to stdout; redirect into reference_returns_agent_count.jsonl
and append to reference_returns.jsonl (make_figures.py reads the agent_count rows from there).
"""
import sys, json, itertools
from multiprocessing import Pool

# reference_policies parses argv at import: argv[1] exe, argv[2] episodes, argv[3] tasks, argv[4] levels
COUNTS = [int(c) for c in sys.argv[3].split(",")]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "0", "10"]
import reference_policies as rp

if __name__ == "__main__":
    jobs = [(60 + i, 0, 10, pol, {"agent_count": n}) for i, (n, pol) in enumerate(itertools.product(COUNTS, rp.POLICIES))]
    with Pool(min(WORKERS, len(jobs))) as p:
        for r in p.imap(rp.run, jobs):
            print(json.dumps(r), flush=True)
