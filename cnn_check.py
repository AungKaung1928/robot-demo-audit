"""Does the drop-test null survive an image policy? A small CNN on the top-camera frame (48x64) plus joint state, trained
to predict action - state, with and without the flagged episodes, 3 seeds, same held-out episodes as drop_test.py.

usage: python cnn_check.py <parquet> --name svla_so100_stacking --frames <cache.npz> [--chunk K]   ->  runs/<name>_cnn[_chunkK].json
First run decodes the top video over HTTP into the cache (~150 s, 1 core); each training run ~125 s on 1 core."""
import argparse
import io
import json
import os
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn

from audit import load_episodes
from drop_test import corrupt, features, flagged

HF = "https://huggingface.co/datasets/lerobot/{}/resolve/main/"
CAM = "observation.images.top"
H, W, FPS = 48, 64, 30
EPOCHS, BATCH, LR = 20, 256, 1e-3
DOSE = (0.2, 0.4)


def decode(name, out):
    """Every top-camera frame of chunk-000/file-000 at HxW RGB, indexed by round(t * FPS)."""
    import av
    c = av.open(HF.format(name) + f"videos/{CAM}/chunk-000/file-000.mp4")
    v = c.streams.video[0]
    v.thread_count = 1
    frames = np.zeros((v.frames, H, W, 3), np.uint8)
    for f in c.decode(v):
        k = int(round(f.time * FPS))
        if k < len(frames):
            frames[k] = f.to_ndarray(width=W, height=H, format="rgb24")
    np.savez(out, frames=frames)


def chunk_actions(action, K):
    """Row t = actions t..t+K-1 side by side (last action repeated past the episode end); K = 1 is the action itself."""
    t = np.arange(len(action))
    return np.hstack([action[np.minimum(t + j, len(action) - 1)] for j in range(K)])


def null_verdict(delta, std_a, std_b, n_seeds):
    """True when the gap is inside 2 seed std; None (undefined) with one seed, whose std is 0 by construction."""
    return bool(abs(delta) < 2 * max(std_a, std_b)) if n_seeds > 1 else None


class Net(nn.Module):
    def __init__(self, n_state, n_act):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32 * 12 + n_state, 128), nn.ReLU(), nn.Linear(128, n_act))

    def forward(self, im, st):
        return self.head(torch.cat([self.enc(im), st], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--name", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--chunk", type=int, default=1, help="predict actions t..t+K-1 (ACT-style chunk); 1 = single action")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    K = a.chunk
    if not os.path.exists(a.frames):
        decode(a.name, a.frames)
    frames = np.load(a.frames)["frames"]
    meta = pq.read_table(io.BytesIO(urllib.request.urlopen(HF.format(a.name) + "meta/episodes/chunk-000/file-000.parquet").read())).to_pydict()
    start = {e: int(round(meta[f"videos/{CAM}/from_timestamp"][j] * FPS)) for j, e in enumerate(meta["episode_index"])}
    assert all(meta[f"videos/{CAM}/file_index"][j] == 0 and meta[f"videos/{CAM}/chunk_index"][j] == 0 for j in range(len(start)))
    eps = load_episodes(a.parquet)
    bad = flagged(json.load(open(f"runs/{a.name}_audit.json"))["per_episode"])
    clean = sorted(set(eps) - bad)
    test = clean[::5]
    train_a = sorted(set(eps) - set(test))
    train_b = sorted(set(train_a) - bad)

    def data(ids, e=eps):
        ids = [i for i in ids if len(e[i][0])]
        fi = np.concatenate([np.clip(start[i] + np.round(eps[i][2] * FPS).astype(int), 0, len(frames) - 1) for i in ids])
        st = np.vstack([features(e[i][1])[:, :-1] for i in ids]).astype(np.float32)
        # target row t = actions t..t+K-1 of the same episode (last action repeated past the end), minus state t
        act = np.vstack([chunk_actions(e[i][0], K) for i in ids]).astype(np.float32)
        return fi, st, act - np.tile(st[:, :e[ids[0]][1].shape[1]], K)

    da = data(train_a)
    sm, ss = da[1].mean(0), da[1].std(0) + 1e-6
    rm, rs = da[2].mean(0), da[2].std(0) + 1e-6      # residual (action - state) scaling
    dt = data(test)

    def batch(d, k):
        return torch.from_numpy(frames[d[0][k]]).permute(0, 3, 1, 2).float() / 255, torch.from_numpy((d[1][k] - sm) / ss)

    def train_eval(ids, seed, e=eps):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        d = data(ids, e)
        net = Net(d[1].shape[1], d[2].shape[1])      # K actions out when chunked
        opt = torch.optim.Adam(net.parameters(), LR)
        for _ in range(a.epochs):
            for k in np.array_split(rng.permutation(len(d[0])), len(d[0]) // BATCH):
                loss = ((net(*batch(d, k)) - torch.from_numpy((d[2][k] - rm) / rs)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            pred = np.vstack([net(*batch(dt, k)).numpy() for k in np.array_split(np.arange(len(dt[0])), 20)]) * rs + rm
        e = pred - dt[2]       # residual error == action error (state is the same on both sides)
        n = e.shape[1] // K    # l1_mean / mse score the first action, comparable across K
        r = {"seed": seed, "l1_mean": round(float(np.abs(e[:, :n]).mean()), 4), "mse": round(float((e[:, :n] ** 2).mean()), 4)}
        if K > 1:
            r["l1_chunk"] = round(float(np.abs(e).mean()), 4)
        return r

    model = f"3-conv CNN on {H}x{W} top frame + state, target action - state, {a.epochs} epochs, Adam {LR}, batch {BATCH}, {a.threads} thread"
    if a.threads > 1:
        model += "s"
    if K > 1:
        model += f", chunk {K} (ACT-style action chunk, no transformer, no VAE)"
    out = {"dataset": a.name, "model": model,
           "test_episodes": test, "dropped": sorted(bad)}
    for arm, ids in (("A_all", train_a), ("B_dropped", train_b)):
        rows = [train_eval(ids, int(s)) for s in a.seeds.split(",")]
        l1s = [r["l1_mean"] for r in rows]
        out[arm] = {"train_episodes": len(ids), "seeds": rows, "l1_mean": round(float(np.mean(l1s)), 4), "l1_seed_std": round(float(np.std(l1s)), 4)}
    out["delta_B_minus_A"] = round(out["B_dropped"]["l1_mean"] - out["A_all"]["l1_mean"], 4)
    out["null"] = null_verdict(out["delta_B_minus_A"], out["A_all"]["l1_seed_std"], out["B_dropped"]["l1_seed_std"], len(a.seeds.split(",")))
    # lag dose, seed 0: delay the actions of a share of the clean training demos (drop_test.corrupt); 0 % is arm B seed 0
    s0 = int(a.seeds.split(",")[0])
    out["dose_lag_corrupted"] = [{"frac": 0.0, **{k: v for k, v in out["B_dropped"]["seeds"][0].items() if k in ("l1_mean", "l1_chunk")}}] + [
        {"frac": f, **{k: v for k, v in train_eval(train_b, s0, corrupt(eps, train_b, f, np.random.default_rng(0))).items() if k in ("l1_mean", "l1_chunk")}}
        for f in DOSE]
    with open(f"runs/{a.name}_cnn{f'_chunk{K}' if K > 1 else ''}.json", "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    print({k: out[k] for k in ("A_all", "B_dropped", "delta_B_minus_A", "null", "dose_lag_corrupted")})


if __name__ == "__main__":
    main()
