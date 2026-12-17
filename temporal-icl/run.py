"""Garg-style temporal ICL experiments."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
import transformers
from transformers import GPT2Config, GPT2Model

from protocol import posterior, query, sample


class GargModel(nn.Module):
    """Interleave x/y tokens and predict labels at the x positions."""
    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Linear(cfg["dim"], cfg["width"])
        self.gpt = GPT2Model(GPT2Config(n_positions=2*cfg["context"]+1,
            n_embd=cfg["width"], n_layer=cfg["layers"], n_head=cfg["heads"],
            use_cache=False, attn_implementation="sdpa", embd_pdrop=0,
            resid_pdrop=0, attn_pdrop=0))
        self.head = nn.Linear(cfg["width"], 1)

    def forward(self, x, y, q, prefix=False):
        labels = nn.functional.pad(y[..., None], (0, x.shape[-1]-1))
        context = torch.stack((x, labels), dim=2).flatten(1,2)
        tokens = torch.cat((context,q[:,None]),dim=1)
        hidden = self.gpt(inputs_embeds=self.embed(tokens)).last_hidden_state
        return self.head(hidden[:,::2] if prefix else hidden[:,-1]).squeeze(-1)


def gen(device, seed, namespace):
    key = hashlib.sha256(f"{namespace}:{seed}".encode()).digest()
    return torch.Generator(device=device).manual_seed(int.from_bytes(key[:8],"little"))


def source_identity():
    return {p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
            for p in ("run.py","protocol.py")}


def atomic(path, write):
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as file:
        write(file)
    os.replace(temporary,path)


def metadata(path,data):
    atomic(path,lambda f: f.write((json.dumps(data,indent=2)+"\n").encode()))


def dot(a,b):
    return (a*b).sum(-1)


@torch.inference_mode()
def emit_eval(out,model,cfg,device,seed,step):
    model.eval()
    rows = {}
    for i,rho in enumerate(cfg["eval_rhos"]):
        split = cfg.get("evaluation","development")
        rng, order = gen(device,seed,split), gen(device,seed,split+":order")
        for offset in range(0,cfg["eval_tasks"],cfg["batch"]):
            b = min(cfg["batch"],cfg["eval_tasks"]-offset)
            x,y,w,z = sample(b,cfg["dim"],cfg["context"],rho,cfg["noise"],rng,device)
            full,last = posterior(x.double(),y.double(),cfg["noise"])
            keep = torch.cat((torch.randperm(x.shape[1]-1,generator=order,device=device),
                              torch.tensor([x.shape[1]-1],device=device)))
            move = torch.cat((keep[-1:],keep[1:-1],keep[:1]))
            for j,a in enumerate(cfg["eval_couplings"]):
                qp,qm = query(x,z,a),query(x,-z,a)
                p,m = model(torch.cat((x,x)),torch.cat((y,y)),torch.cat((qp,qm))).chunk(2)
                bp,bm = dot(full,qp),dot(full,qm)
                target = dot(w,qp)
                raw = (p-target).square()
                contrast = (p-m)/2
                values = dict(clean=raw,bayes=(bp-target).square(),
                    last=(dot(last,qp)-target).square(),excess=(p-bp).square(),
                    innovation=(contrast-math.sqrt(1-a*a)*dot(w,z)).square(),
                    innovation_excess=(contrast-(bp-bm)/2).square()/(1-a*a))
                if a in (0,max(cfg["eval_couplings"])):
                    values["shuffle_delta"] = (model(x[:,keep],y[:,keep],qp)-target).square()-raw
                    values["anchor_delta"] = (model(x[:,move],y[:,move],qp)-target).square()-raw
                for key,value in values.items():
                    rows.setdefault(f"r{i}_a{j}_{key}",[]).append(value.cpu().numpy())
    records = {k:np.concatenate(v) for k,v in rows.items()}
    atomic(out/f"metrics-{step:08d}.npz",lambda f: np.savez_compressed(f,**records))
    return {f"eval/{k}":float(v.mean()) for k,v in records.items()}


def track(cfg,out):
    project = os.environ.get("WANDB_PROJECT")
    if not project:
        return nullcontext()
    import wandb
    run_id = hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:20]
    return wandb.init(project=project,id=run_id,resume="allow",config=cfg,
                      name=out.name,dir=str(out.resolve()))


def train(args):
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    lock = out/"train.lock"
    lock.mkdir()
    try:
        return train_locked(args,out)
    finally:
        lock.rmdir()


def train_locked(args,out):
    excluded = {"action","output","deadline_seconds","resume"}
    cfg = {k:v for k,v in vars(args).items() if k not in excluded}
    if min(args.dim,args.batch,args.width,args.layers,args.heads,args.steps,args.eval_tasks,
           args.checkpoint_every)<1 or args.context<2 or args.width%args.heads:
        raise ValueError("invalid model, context or execution size")
    if not (math.isfinite(args.noise) and args.noise>0 and math.isfinite(args.lr)
            and args.lr>0 and 0<=args.mix_independent<=1):
        raise ValueError("noise and LR must be positive; mixing must be in [0,1]")
    if any(not 0<=v<1 for v in [args.rho,args.coupling,*args.eval_rhos,*args.eval_couplings]):
        raise ValueError("rho and coupling must be in [0,1)")
    if 0 not in args.eval_couplings or len(set(args.eval_couplings))!=len(args.eval_couplings):
        raise ValueError("evaluation couplings must be unique and include zero")
    if args.seed==args.eval_seed:
        raise ValueError("train and evaluation seeds must differ")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu for smoke")
    if args.precision=="bf16" and (args.device!="cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 requires supported CUDA hardware")
    cfg["source_sha256"] = source_identity()
    cfg["torch"] = str(torch.__version__)
    cfg["transformers"] = transformers.__version__
    manifest,latest = out/"config.json",out/"latest.pt"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text(encoding="utf-8"))!=cfg:
            raise ValueError("resume requires --resume and identical config and source")
    elif args.resume:
        raise ValueError("no run to resume")
    else:
        metadata(manifest,cfg)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng,mix_rng = gen(device,args.seed,"train:data"),gen(device,args.seed,"train:mix")
    model = GargModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0)
    step = 0
    if latest.exists():
        state = torch.load(latest,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        mix_rng.set_state(state["mix_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        step = state["step"]
    saved = step if latest.exists() else -1
    halt = False

    def stop(*_):
        nonlocal halt
        halt = True

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,stop)
    began = time.monotonic()
    train_seconds = 0.0
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()

    def save(evaluate=True):
        nonlocal saved
        state = dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                     rng=rng.get_state(),mix_rng=mix_rng.get_state(),torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None)
        saving = time.monotonic()
        atomic(latest,lambda f: torch.save(state,f))
        io_seconds = time.monotonic()-saving
        saved = step
        metrics = {}
        if evaluate:
            atomic(out/f"model-{step:08d}.pt",lambda f: torch.save(model.state_dict(),f))
            metrics = emit_eval(out,model,cfg,device,args.eval_seed,step)
        status = dict(step=step,budget=args.steps,wall_seconds=time.monotonic()-began,
              train_host_seconds_this_invocation=train_seconds,checkpoint_seconds=io_seconds,
              snapshot_and_eval_seconds=time.monotonic()-saving-io_seconds,
              peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None)
        print(json.dumps(status),flush=True)
        if tracker is not None and evaluate:
            tracker.log({**metrics,**{f"runtime/{k}":v for k,v in status.items() if v is not None}},
                        step=step)

    early = {0,1,2,5,10,20,50,100,200,500,1000,2000,5000}
    def scheduled(step):
        return step in early or step%args.checkpoint_every==0 or step==args.steps

    def run_loop():
        nonlocal step,train_seconds
        if saved<0 or scheduled(step) and not (out/f"metrics-{step:08d}.npz").exists():
            save()
        while step<args.steps:
            if halt or (args.deadline_seconds and time.monotonic()-began>=args.deadline_seconds):
                if step!=saved:
                    save(evaluate=False)
                return 75
            started = time.monotonic()
            model.train()
            x,y,w,z = sample(args.batch,args.dim,args.context,args.rho,args.noise,rng,device)
            q = query(x,z,args.coupling)
            if args.mix_independent:
                iid = torch.rand(args.batch,1,generator=mix_rng,device=device)<args.mix_independent
                q = torch.where(iid,z,q)
            prefix = args.objective=="prefix"
            target = dot(w,q)
            if prefix:
                target = torch.cat((y,target[:,None]),dim=1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16) if args.precision=="bf16" else nullcontext():
                prediction = model(x,y,q,prefix)
            loss = (prediction.float()-target).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            train_seconds += time.monotonic()-started
            step += 1
            if scheduled(step):
                save()
        return 0

    if step==args.steps and (out/f"metrics-{step:08d}.npz").exists():
        return 0
    with track(cfg,out) as tracker:
        return run_loop()


def heldout(args):
    cfg = json.loads((args.run/"config.json").read_text(encoding="utf-8"))
    if cfg["source_sha256"]!=source_identity() or cfg["torch"]!=str(torch.__version__) or (
            cfg["transformers"]!=transformers.__version__):
        raise ValueError("evaluation requires the recorded source and package versions")
    if args.eval_seed in {cfg["seed"],cfg["eval_seed"]}:
        raise ValueError("use a new evaluation seed")
    committed = torch.load(args.run/"latest.pt",map_location="cpu",weights_only=True)["step"]
    cfg.update(eval_seed=args.eval_seed,evaluation="held-out",evaluated_through=committed)
    snapshots = sorted(args.run.glob("model-*.pt"))
    args.output.mkdir(parents=True,exist_ok=False)
    metadata(args.output/"config.json",cfg)
    model = GargModel(cfg).to(args.device)
    for path in snapshots:
        step = int(path.stem.split("-")[1])
        if step<=committed:
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            emit_eval(args.output,model,cfg,args.device,args.eval_seed,step)


def pilot(args):
    began = time.monotonic()
    for seed in args.seeds:
        for rho,a in [(0,0),(0,.9),(.9,0),(.9,.9)]:
            out = args.root/f"rho-{rho:g}_a-{a:g}_seed-{seed}"
            left = int(args.deadline_seconds-(time.monotonic()-began)) if args.deadline_seconds else 0
            if args.deadline_seconds and left<=0:
                return 75
            cmd = [sys.executable,__file__,"train","--output",str(out),"--rho",str(rho),
                   "--coupling",str(a),"--seed",str(seed),"--steps",str(args.steps),
                   "--device",args.device,"--precision",args.precision,"--deadline-seconds",str(left)]
            if (out/"config.json").exists():
                cmd.append("--resume")
            code = subprocess.run(cmd).returncode
            if code:
                return code
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    t = sub.add_parser("train")
    t.add_argument("--output",type=Path,required=True)
    for key,value in dict(dim=20,context=40,batch=64,width=64,layers=3,heads=2,eval_tasks=256,
                          checkpoint_every=2000,seed=0,steps=10000,eval_seed=1000003,
                          deadline_seconds=0).items():
        t.add_argument("--"+key.replace("_","-"),type=int,default=value)
    for key,value in dict(rho=0.,coupling=0.,noise=.3,mix_independent=0.,lr=.0001).items():
        t.add_argument("--"+key.replace("_","-"),type=float,default=value)
    t.add_argument("--eval-rhos",type=float,nargs="+",default=[0,.9])
    t.add_argument("--eval-couplings",type=float,nargs="+",default=[0,.25,.5,.729,.81,.9])
    t.add_argument("--objective",choices=["final","prefix"],default="final")
    t.add_argument("--resume",action="store_true")
    p = sub.add_parser("pilot")
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--steps",type=int,default=10000)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--deadline-seconds",type=int,default=0)
    h = sub.add_parser("evaluate")
    h.add_argument("--run",type=Path,required=True)
    h.add_argument("--output",type=Path,required=True)
    h.add_argument("--eval-seed",type=int,required=True)
    for command in (t,p,h):
        command.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    for command in (t,p):
        command.add_argument("--precision",choices=["fp32","bf16"],default="fp32")
    v = sub.add_parser("plot")
    v.add_argument("--root",type=Path,required=True)
    v.add_argument("--output",type=Path,required=True)
    v.add_argument("--eval-rho",type=float,default=.9)
    v.add_argument("--linked",type=float,default=.9)
    s = sub.add_parser("summarize")
    s.add_argument("--root",type=Path,required=True)
    s.add_argument("--start",type=int,required=True)
    s.add_argument("--end",type=int,required=True)
    s.add_argument("--eval-rho",type=float,default=.9)
    args = parser.parse_args()
    if args.action in ("train","pilot") and args.deadline_seconds<0:
        parser.error("deadline must be nonnegative")
    if args.action=="train":
        return train(args)
    if args.action=="pilot":
        return pilot(args)
    if args.action=="evaluate":
        heldout(args)
    elif args.action=="summarize":
        from plot_results import summarize
        print(json.dumps(summarize(args.root,args.start,args.end,args.eval_rho),indent=2))
    else:
        from plot_results import render
        render(args.root,args.output,args.eval_rho,args.linked)
    return 0


if __name__=="__main__":
    sys.exit(main())
