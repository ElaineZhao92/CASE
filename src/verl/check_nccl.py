"""Quick 2-GPU NCCL all-reduce health check.

Run after a restart to verify the node's inter-GPU interconnect (cards 2,3) works
BEFORE launching a 2-card GRPO round. A broken interconnect makes this HANG; a
healthy one prints "NCCL 2-card OK" within a few seconds.

    CUDA_VISIBLE_DEVICES=2,3 timeout 120 \
      path_to_python_env src/verl/check_nccl.py

rc 0 + "NCCL 2-card OK" => 2-card is usable.  Timeout / hang => interconnect broken.
"""
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29577")
    dist.init_process_group("nccl", rank=rank, world_size=2)
    torch.cuda.set_device(rank)
    t = torch.ones(1024, device=f"cuda:{rank}") * (rank + 1)
    dist.all_reduce(t)              # hangs here if the interconnect is broken
    torch.cuda.synchronize()
    if rank == 0:
        print("NCCL 2-card OK; all_reduce sum =", int(t[0].item()))
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(_worker, nprocs=2)
