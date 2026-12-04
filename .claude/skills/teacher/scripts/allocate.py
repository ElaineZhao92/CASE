"""Dynamic problem-budget allocation across benchmarks (Step 2).

Allocates a total of BUDGET problems proportionally to each benchmark's failure
count, with a per-benchmark FLOOR, then fixes rounding so the parts sum to BUDGET
exactly. Import `allocate`, or run as a CLI on a failures.json file.

    from allocate import allocate
    alloc = allocate(n_apps, n_lcb, n_bcb)   # e.g. {'apps': 50, 'lcb': 65, 'bcb': 85}

    $ python3 allocate.py workdir/code0/rounds/round_00/failures.json
"""


def allocate(n_apps, n_lcb, n_bcb, budget=200, floor=30):
    total_fail = max(n_apps + n_lcb + n_bcb, 1)
    raw = {
        "apps": budget * n_apps / total_fail,
        "lcb": budget * n_lcb / total_fail,
        "bcb": budget * n_bcb / total_fail,
    }
    alloc = {k: max(floor, round(v)) for k, v in raw.items()}
    # adjust rounding to hit exactly `budget`, applied to the largest bucket
    diff = budget - sum(alloc.values())
    alloc[max(alloc, key=lambda k: raw[k])] += diff
    return alloc


if __name__ == "__main__":
    import json
    import sys

    fail = json.load(open(sys.argv[1]))
    alloc = allocate(
        fail["apps"]["n_failures"],
        fail["lcb"]["n_failures"],
        fail["bcb"]["n_failures"],
    )
    print(alloc, "total:", sum(alloc.values()))
