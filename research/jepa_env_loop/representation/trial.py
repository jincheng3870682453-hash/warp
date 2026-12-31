"""Episode-delayed JEPA training. Only the student stem and residual blocks can change."""
import argparse
import copy
import io
import math
import os
import platform

import numpy as np
import torch
from torch import nn

from research.jepa_turn_h8.candidate import load_wide
from .corpus import HERE, ROOT, BASE, H, COLD, SOURCE, SEEDS, sha, put, pool, load

MODES = ("real", "shift", "past", "head_only")
BATCH = 96
PASSES = 2
IN_SCALE = 0.004
OUT_SCALE = 0.016
LR_ENCODER = 0.0002
LR_HEAD = 0.002
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def setup():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if DEVICE == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("run via representation.audit for deterministic CUDA")


def source_files():
    paths = [ROOT / "mjepa/core.py", ROOT / "research/jepa_turn_h8/candidate.py",
             *(ROOT / f"results/solve_v2/wide_s{i}.pt" for i in SEEDS),
             BASE / "data.py", BASE / "sources.json", *(BASE / f"{k}.npz" for k in SOURCE)]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def protocol():
    files = ["corpus.py", "trial.py", "probe.py", *[t + ext for t in COLD for ext in (".json",".npz")]]
    return dict(sources=source_files(), frozen={p:sha(HERE/p) for p in files},
                inputs={k:list(v) for k,v in COLD.items()}, seeds=list(SEEDS),
                train_first_n=SOURCE, order=list(SOURCE), horizon=H, fps=50,
                update="end of each recorded episode only; two shuffled passes, no test update",
                modes=list(MODES), batch=BATCH, passes=PASSES, scale=[IN_SCALE, OUT_SCALE],
                lr=[LR_ENCODER,LR_HEAD], optimizer="AdamW wd=0.0001, clip norm=1",
                train_target="8-frame difference of fixed teacher maps before pooling; past control 2 frames",
                primary="whole-episode MSE of signed 16x16 image changes t+8 minus t from the two differences of three frozen 128-D embeddings",
                primary_rule="positive paired lower 95% bound vs base AND shift, gain vs base in all three target tasks; test past separately",
                split="per new task 0..5 ridge calibration, 6..7 validation, refit 0..7, locked test 8..23",
                retention="cups 30..35 calibration, 36..49 test; coffee 12..15 calibration, 16..23 test; refit matched probes",
                zero_shot="ridge fit only on source calibration episodes; no target data used for training or penalty",
                intervals="mean seeds within episode; paired bootstrap 10000 draws stratified within task; no inference to new tasks or seeds",
                secondary="last-frame persistence, pooled pixel ridge, wrong-time, backward change, teacher-delta readout, effective ranks, early-vs-late transfer",
                environment=dict(python=platform.python_version(),torch=str(torch.__version__),
                                 numpy=np.__version__,device=torch.cuda.get_device_name() if DEVICE=="cuda" else "cpu"))


def locked():
    saved, current = load(HERE/"lock.json"), protocol()
    for key in current:
        if key != "environment" and current[key] != saved[key]:
            raise ValueError("locked protocol differs: " + key)
    return sha(HERE/"lock.json")


def frames(a, device=DEVICE):
    return torch.as_tensor(a, dtype=torch.float32, device=device)[:, None] / 255.


def maps(w):
    return nn.Sequential(w.stem, w.blocks)


def predictor():
    return nn.Sequential(nn.Conv2d(64, 48, 3, padding=1, bias=False), nn.SiLU(),
                         nn.Conv2d(48, 32, 3, padding=1, bias=False))


def delta(a, b, c):
    return torch.cat((b-a, c-b), dim=1) / IN_SCALE


def target(teacher, mode):
    current = teacher[2:-H]
    y = (teacher[2+H:] - current) / OUT_SCALE
    if mode == "shift":
        return y.roll(len(y)//2, 0)
    if mode == "past":
        return (current - teacher[:-H-2]) / 0.006
    if mode not in ("real", "head_only"):
        raise ValueError(mode)
    return y


def series(enc, head, x):
    # Input ends at the forecast cutoff. GroupNorm operates per example.
    if len(x) < 3:
        raise ValueError("need three observations")
    z = torch.cat([enc(chunk) for chunk in x.split(128)])
    return torch.cat([head(q) for q in delta(z[:-2], z[1:-1], z[2:]).split(128)])


def copy_state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


class Loop:
    """Commit a forecast for every eligible time; reveal outcomes only afterwards."""
    def __init__(self, w, head, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.enc = copy.deepcopy(maps(w)).requires_grad_(mode != "head_only")
        self.head = copy.deepcopy(head)
        self.mode = mode
        params = [{"params":self.head.parameters(), "lr":LR_HEAD}]
        if mode != "head_only":
            params.append({"params":self.enc.parameters(), "lr":LR_ENCODER})
        self.opt = torch.optim.AdamW(params, weight_decay=1e-4, foreach=False)
        self.pending = None

    @torch.no_grad()
    def forecast(self, prefix):
        if self.pending is not None:
            raise RuntimeError("unsettled forecasts")
        if (prefix.ndim != 4 or tuple(prefix.shape[1:]) != (1,64,64) or
                not prefix.is_floating_point() or not prefix.isfinite().all() or
                prefix.min() < 0 or prefix.max() > 1):
            raise ValueError("require normalized grey frames")
        self.pending = series(self.enc, self.head, prefix)
        self.prefix = prefix.detach().clone()
        return self.pending.clone()

    def settle(self, x, teacher, seed):
        n = len(x)-H-2
        if (self.pending is None or len(self.pending) != n or len(teacher) != len(x)
                or teacher.requires_grad or not torch.equal(self.prefix,x[:-H])
                or tuple(teacher.shape[1:]) != (32,16,16) or not teacher.isfinite().all()):
            raise ValueError("issue forecasts for this complete episode first")
        truth = target(teacher,"real")
        mse = float((self.pending-truth).double().square().mean()) * OUT_SCALE**2
        hold = float(truth.double().square().mean()) * OUT_SCALE**2
        self.pending = self.prefix = None
        y = target(teacher,self.mode)
        rand = torch.Generator().manual_seed(seed)
        steps = 0
        for _ in range(PASSES):
            for ids in torch.randperm(n,generator=rand).split(BATCH):
                i = ids.to(x.device)
                self.opt.zero_grad(set_to_none=True)
                z = self.enc(torch.cat([x[i], x[i+1], x[i+2]]))
                output = self.head(delta(*z.chunk(3)))
                loss = (output-y[i]).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*self.enc.parameters(),*self.head.parameters()],
                                               1., error_if_nonfinite=True, foreach=False)
                self.opt.step()
                steps += 1
        return dict(n=n, updates=steps, issued_mse=mse, hold=hold)


def train(seed, arrays):
    w = load_wide(seed,DEVICE)
    torch.manual_seed(7200+seed)
    head = predictor().to(DEVICE)
    learners = {m:Loop(w,head,m) for m in MODES}
    logs, states = [], {}
    for task, stop in SOURCE.items():
        for episode, a in enumerate(arrays[task][:stop]):
            x = frames(a)
            for model in learners.values():
                model.forecast(x[:-H])
            with torch.no_grad():
                teacher = torch.cat([w.teacher_enc[:2](q) for q in x.split(128)])
            result = {k:v.settle(x,teacher,50000*seed+len(logs)) for k,v in learners.items()}
            logs.append(dict(task=task,episode=episode,scores=result))
        if task == "cups_open":
            states["A"] = copy_state(learners["real"].enc)
        print(seed, task, len(logs), "episodes", flush=True)
    for k,v in learners.items():
        states[k] = copy_state(v.enc)
    baseline = copy_state(maps(w))
    movement = {k:math.sqrt(sum(float((value[n]-p).double().square().sum())
                                    for n,p in baseline.items())) for k,value in states.items()}
    if movement["head_only"] != 0 or not (movement["real"] > 0):
        raise ArithmeticError("encoder isolation failed")
    del states["head_only"]
    return dict(seed=seed, models=states, auxiliary=copy_state(learners["real"].head),
                lock=sha(HERE/"lock.json")), dict(seed=seed,l2=movement,episodes=logs)


def archive(seed):
    path = HERE/f"student_s{seed}.pt"
    if load(HERE/"training.json")["sha256"][path.name] != sha(path):
        raise ValueError("altered encoder")
    pack = torch.load(path, map_location="cpu", weights_only=True)
    if pack["seed"] != seed or pack["lock"] != sha(HERE/"lock.json"):
        raise ValueError("incorrect binding")
    return pack


def save_models():
    locked()
    arrays = {name:pool(name)[:n].copy() for name,n in SOURCE.items()}
    output = dict(lock=sha(HERE/"lock.json"), sha256={}, runs=[])
    for s in SEEDS:
        path = HERE / f"student_s{s}.pt"
        pack, details = train(s,arrays)
        if not path.exists():
            buf = io.BytesIO()
            torch.save(pack,buf)
            with path.open("xb") as f:
                f.write(buf.getvalue())
        back = torch.load(path,map_location="cpu",weights_only=True)
        if set(pack) != set(back) or any(pack[k] != back[k] for k in ("seed","lock")):
            raise ValueError("wrong checkpoint metadata")
        for name in ("models","auxiliary"):
            torch.testing.assert_close(pack[name],back[name],rtol=0,atol=0)
        output["sha256"][path.name] = sha(path)
        output["runs"].append(details)
        print(path.name,path.stat().st_size,sha(path),details["l2"],flush=True)
    put("training.json",output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["lock","train","check"])
    args = parser.parse_args()
    setup()
    if args.action == "lock":
        put("lock.json",protocol())
    elif args.action == "train":
        save_models()
    else:
        print(locked())
        for s in SEEDS:
            print(s, list(archive(s)["models"]))
