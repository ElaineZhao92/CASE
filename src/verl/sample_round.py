"""Pick round R's curriculum from a problem bank, up-weighting the SKILLS the
student failed in round R-1 (failure-driven). Writes
<out_dir>/rounds/round_RR/teacher_problems.json. Generic over experiment.
Usage: python sample_round.py <R> --out-dir workdir/<exp> --bank <bank.json> [--n 24]
"""
import json, os, sys, random, argparse

ap = argparse.ArgumentParser()
ap.add_argument("r", type=int)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--bank", required=True)
ap.add_argument("--n", type=int, default=24)
a = ap.parse_args()

bank = json.load(open(a.bank))
rng = random.Random(7000 + a.r)
weight = {i: 1.0 for i in range(len(bank))}
fp = os.path.join(a.out_dir, "rounds", f"round_{a.r-1:02d}", "failures.json")
if os.path.exists(fp):
    fails = {f["entry_point"]: f.get("pass_rate", 0.0) for f in json.load(open(fp))}
    for i, o in enumerate(bank):
        if o["entry_point"] in fails:
            weight[i] += 4.0 * (1.0 - fails[o["entry_point"]]) + 1.0

pool = list(range(len(bank))); w = [weight[i] for i in pool]; chosen = []
while len(chosen) < min(a.n, len(bank)):
    j = rng.choices(range(len(pool)), weights=w, k=1)[0]
    chosen.append(pool.pop(j)); w.pop(j)
probs = [bank[i] for i in chosen]

d = os.path.join(a.out_dir, "rounds", f"round_{a.r:02d}")
os.makedirs(d, exist_ok=True)
json.dump(probs, open(os.path.join(d, "teacher_problems.json"), "w"), indent=2, ensure_ascii=False)
nfw = sum(1 for i in chosen if weight[i] > 1.0)
print(f"round {a.r}: sampled {len(probs)} problems ({nfw} re-drilling last round's failed skills)")
