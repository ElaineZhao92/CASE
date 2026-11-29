#!/usr/bin/env python3
"""Reserve GPUs by holding their memory (idle — no real compute), so nothing else
can grab them. Grows into memory as other jobs free it, so partially-occupied GPUs
get fully secured once their current tenant exits.

Release (frees all held memory and exits cleanly) by EITHER:
  * touch <stop-file>            (default: workdir/GPU_HOLD.STOP)
  * kill <pid>                   (SIGTERM/SIGINT are caught -> graceful free)

Usage:
  python src/verl/gpu_hold.py --gpus 0,1,2,3 --frac 0.90
Options:
  --gpus         comma list of physical GPU ids to hold (default 0,1,2,3)
  --frac         fraction of each GPU's CURRENTLY-FREE memory to grab per pass (0.90)
  --reserve-mb   headroom left free on each GPU so allocs never fully saturate (1024)
  --interval     seconds between grow/status passes (20)
  --stop-file    sentinel path; `touch` it to release and exit
  --spin         also run a tiny matmul so nvidia-smi shows util>0 (default off)
"""
import argparse, os, signal, sys, time

STOP = False
def _sig(*_):
    global STOP
    STOP = True
signal.signal(signal.SIGTERM, _sig)
signal.signal(signal.SIGINT, _sig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--frac", type=float, default=0.90)
    ap.add_argument("--reserve-mb", type=int, default=1024)
    ap.add_argument("--interval", type=float, default=20.0)
    ap.add_argument("--stop-file", default="workdir/GPU_HOLD.STOP")
    ap.add_argument("--spin", action="store_true")
    a = ap.parse_args()

    # Map requested physical GPUs to cuda:0..N-1 inside this process.
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus
    ids = [g for g in a.gpus.split(",") if g != ""]
    if os.path.exists(a.stop_file):
        os.remove(a.stop_file)

    import torch
    n = torch.cuda.device_count()
    if n < len(ids):
        print(f"[gpu_hold] WARN: only {n} of {len(ids)} requested GPUs visible", flush=True)
    holders = [[] for _ in range(n)]           # list of tensors per device
    spinners = []
    reserve = a.reserve_mb * 1024 * 1024
    print(f"[gpu_hold] pid={os.getpid()} holding physical GPUs [{a.gpus}] "
          f"frac={a.frac} reserve={a.reserve_mb}MB stop-file={a.stop_file}", flush=True)

    def grab():
        for d in range(n):
            try:
                free, total = torch.cuda.mem_get_info(d)
            except Exception as e:
                print(f"[gpu_hold] cuda:{d} mem_get_info failed: {e}", flush=True); continue
            want = int((free - reserve) * a.frac)
            if want <= 0:
                continue
            try:
                holders[d].append(torch.empty(want, dtype=torch.uint8, device=f"cuda:{d}"))
            except RuntimeError as e:
                print(f"[gpu_hold] cuda:{d} alloc {want//2**20}MB failed (ok): {e}", flush=True)

    grab()
    if a.spin:
        for d in range(n):
            spinners.append(torch.randn(1024, 1024, device=f"cuda:{d}"))

    while not STOP:
        if os.path.exists(a.stop_file):
            print(f"[gpu_hold] stop-file detected -> releasing", flush=True); break
        grab()  # claim any memory other jobs have since freed
        held = []
        for d in range(n):
            free, total = torch.cuda.mem_get_info(d)
            held.append(f"phys{ids[d] if d < len(ids) else d}:{(total-free)//2**20}/{total//2**20}MB")
        print(f"[gpu_hold] {time.strftime('%H:%M:%S')} used " + " ".join(held), flush=True)
        if a.spin:
            for s in spinners:
                _ = s @ s
        time.sleep(a.interval)

    # graceful release
    for d in range(n):
        holders[d].clear()
    spinners.clear()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    if os.path.exists(a.stop_file):
        os.remove(a.stop_file)
    print("[gpu_hold] released all memory, exiting", flush=True)

if __name__ == "__main__":
    main()
