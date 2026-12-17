"""Bounded CUDA benchmark for the actual Garg-style training step."""
import argparse
from contextlib import nullcontext
import json
import resource
import time

import torch

from protocol import query, sample
from run import GargModel, dot, gen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=150)
    args = parser.parse_args()
    if min(args.threads, args.batch, args.warmup, args.steps) < 1:
        parser.error("threads, batch, warmup and steps must be positive")
    torch.set_num_interop_threads(1)
    if args.matrix:
        settings = [(1, "fp32", 64), (3, "fp32", 64), (1, "bf16", 64),
                    (3, "bf16", 64), (1, "bf16", 128)]
        for threads,precision,batch in settings + settings[::-1]:
            measure(argparse.Namespace(threads=threads,precision=precision,batch=batch,
                                       warmup=args.warmup,steps=args.steps))
    else:
        measure(args)


def measure(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = torch.device("cuda")
    rng = gen(device, 0, "benchmark")
    model = GargModel(dict(dim=20, context=40, width=64, heads=2, layers=3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)

    def step():
        x, y, w, z = sample(args.batch, 20, 40, .9, .3, rng, device)
        q = query(x, z, .9)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if args.precision == "bf16" else nullcontext():
            prediction = model(x, y, q)
        loss = (prediction.float() - dot(w, q)).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        return loss

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    cpu_start = time.process_time()
    for _ in range(args.steps):
        loss = step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(json.dumps({**vars(args), "seconds": elapsed,
        "updates_s": args.steps / elapsed, "prompts_s": args.steps * args.batch / elapsed,
        "cpu_cores_mean": (time.process_time() - cpu_start) / elapsed,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
        "last_loss": loss.item()}), flush=True)


if __name__ == "__main__":
    main()
