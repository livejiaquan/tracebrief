"""Few-shot site adaptation of detector v5 on CPU (recall-up study, PREREG.md section 6).

Model code, loss, EMA, optimiser settings, augmentation, data pools and v5's per-epoch training mix are
imported unchanged from detector-v5/code/train_v5.py (read-only). Only the schedule differs:
- init: detector-v5/runs/v5/best.pth (v5, epoch 6), strict load, hash checked;
- every iteration: 4 labelled site frames (the arm's N A-side frames, reshuffled on each pass) + 4 replay
  frames from train_v5.epoch_records(sets, 9) (v5's mix: v4 per-epoch mix + all Mendeley training frames);
  N = 0 (control): 8 replay frames;
- 600 iterations, lr 2.5e-4, linear warm-up 50 iterations, cosine to 0.1x at iteration 600; no early stopping,
  no checkpoint selection: the EMA weights after the last iteration are saved as final.pth.

Usage: train_adapt.py --n 100 --seed 1 --out runs/B100_s1 [--threads 5] [--iters 600]
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
V5 = Path(os.environ["TB_HOME"]) / "stage2" / "detector-v5"
sys.path.insert(0, str(V5 / "code"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train_v5 as tv  # noqa: E402
from yolox.utils import ModelEMA  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
V5_CKPT = V5 / "runs/v5/best.pth"
V5_CKPT_SHA256 = "7c74e3c3e1f8a5e97f9c4fede822bafdcf0dd9e8ce476e09206cb6b067c52f1f"
SEED_BASE = 20261209
LR = 2.5e-4
WARMUP = 50
SITE_PER_BATCH = 4
BATCH = 8
REPLAY_EPOCH = 9


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def site_records(keys):
    d = json.loads((BASE / "data/site_A/site_A.json").read_text())
    by_key = {r["key"]: r for r in d["images"]}
    out = []
    for k in keys:
        r = by_key[k]
        out.append({"path": str(BASE / "data/site_A" / r["file_name"]), "boxes": r["boxes"], "ignore": [], "domain": "loco_site",
                    "group": "sub3_A", "has_forklift": bool(r["boxes"]), "key": k})
    return out


class Stream:
    """Endless reshuffled pass over a dataset (seeded)."""

    def __init__(self, ds, seed):
        self.ds, self.rng, self.order = ds, random.Random(seed), []
        self.passes = 0

    def take(self, n):
        out = []
        for _ in range(n):
            if not self.order:
                self.order = list(range(len(self.ds)))
                self.rng.shuffle(self.order)
                self.passes += 1
            out.append(self.ds[self.order.pop()])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, choices=[0, 50, 100, 200])
    ap.add_argument("--seed", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--iters", type=int, default=600)
    a = ap.parse_args()
    out = a.out if a.out.is_absolute() else BASE / a.out
    if (out / "final.pth").exists():
        sys.exit("final.pth exists; single pass")
    out.mkdir(parents=True, exist_ok=True)
    seed = SEED_BASE + a.seed
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    split = json.loads((BASE / "meta/split.json").read_text())
    keys = split["draws"][str(a.seed)][str(a.n)] if a.n else []
    assert len(keys) == a.n and set(keys) <= set(split["A"])
    site = site_records(keys)
    sets = tv.data_sets()
    replay = tv.epoch_records(sets, REPLAY_EPOCH)
    net = tv.model("S")
    if sha(V5_CKPT) != V5_CKPT_SHA256:
        sys.exit("v5 checkpoint hash mismatch")
    ck = torch.load(V5_CKPT, map_location="cpu", weights_only=True)
    net.load_state_dict(ck["model"])  # strict
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.0005)
    ema = ModelEMA(net, decay=.99)
    n_site = SITE_PER_BATCH if a.n else 0
    site_stream = Stream(tv.TrainFrames(site, seed * 10 + 1), seed * 10 + 2) if a.n else None
    replay_stream = Stream(tv.TrainFrames(replay, seed * 10 + 3), seed * 10 + 4)
    config = {"n": a.n, "seed": a.seed, "torch_seed": seed, "iters": a.iters, "batch": BATCH, "site_per_batch": n_site,
              "replay_per_batch": BATCH - n_site, "lr": LR, "warmup_iters": WARMUP, "cosine_to": 0.1, "weight_decay": .0005,
              "ema_decay": .99, "grad_clip": 10, "l1_loss": True, "threads": a.threads, "init": str(V5_CKPT),
              "init_sha256": V5_CKPT_SHA256, "init_epoch": ck["epoch"], "site_keys": keys,
              "site_forklift_boxes": sum(len(r["boxes"]) for r in site), "site_images_with_forklift": sum(r["has_forklift"] for r in site),
              "replay": f"train_v5.epoch_records(sets, {REPLAY_EPOCH})", "replay_images": len(replay),
              "code_sha256": sha(__file__), "train_v5_sha256": sha(V5 / "code/train_v5.py"),
              "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "training_config.json").write_text(json.dumps(config, indent=1))
    log = (out / "train.log").open("a")
    net.train()
    net.head.use_l1 = True
    t0 = time.monotonic()
    losses = []
    for it in range(1, a.iters + 1):
        items = (site_stream.take(n_site) if n_site else []) + replay_stream.take(BATCH - n_site)
        images, labels = tv.collate(items)
        lr = LR * min(1.0, it / WARMUP) * (.1 + .9 * (1 + math.cos(math.pi * it / a.iters)) / 2)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = net(images, labels)["total_loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at iteration {it}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
        opt.step()
        ema.update(net)
        losses.append(float(loss.detach()))
        if it % 25 == 0 or it == 1:
            el = time.monotonic() - t0
            print("ITER", it, "loss", round(losses[-1], 4), "mean25", round(sum(losses[-25:]) / len(losses[-25:]), 4),
                  "lr", f"{lr:.3e}", "elapsed_s", round(el, 1), "s_per_iter", round(el / it, 3), file=log, flush=True)
    wall = time.monotonic() - t0
    torch.save({"model": ema.ema.state_dict(), "iters": a.iters, "config": config}, out / "final.pth")
    fin = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "iters": a.iters, "wall_s": round(wall, 1),
           "s_per_iter": round(wall / a.iters, 3), "threads": a.threads, "final_sha256": sha(out / "final.pth"),
           "site_passes": site_stream.passes if site_stream else 0, "replay_passes": replay_stream.passes,
           "mean_loss_first50": sum(losses[:50]) / 50, "mean_loss_last50": sum(losses[-50:]) / 50}
    (out / "TRAINING_FINISHED").write_text(json.dumps(fin, indent=1))
    print("DONE", json.dumps(fin), file=log, flush=True)


if __name__ == "__main__":
    main()
