"""Contact sheet: first, middle and last top-camera frame of every flagged episode, then of a seeded random sample
of unflagged ones (miss check), decoded over HTTP range reads (no full video download). Episode 0 is the reference row.

usage: python scripts/video_frames.py svla_so100_stacking   ->  docs/<name>_flagged_frames.jpg
       python scripts/video_frames.py svla_so100_pickplace 31,39   ->  docs/<name>_ep31_39.jpg (given episodes only, untracked)"""
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

import av
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drop_test import flagged  # noqa: E402

HF = "https://huggingface.co/datasets/lerobot/{}/resolve/main/"
CAM = "observation.images.top"
TILE = (256, 192)
SAMPLE = 5       # unflagged episodes drawn with random.Random(0)


def frame_at(c, v, t):
    """First decoded frame at or after t seconds."""
    c.seek(int(max(t - 0.5, 0) / v.time_base), stream=v, backward=True)
    img = None
    for f in c.decode(v):
        img = f.to_image()
        if f.time is not None and f.time >= t - 1e-3:
            break
    return img


def main(name, only=None):
    base = HF.format(name)
    meta = pq.read_table(io.BytesIO(urllib.request.urlopen(base + "meta/episodes/chunk-000/file-000.parquet").read())).to_pydict()
    rows = json.loads((ROOT / "runs" / f"{name}_audit.json").read_text())["per_episode"]
    bad = flagged(rows)
    clean = sorted(r["episode"] for r in rows if r["episode"] not in bad and r["episode"] != 0)
    eps = [0] + (only if only else sorted(bad) + sorted(random.Random(0).sample(clean, SAMPLE)))
    sheet = Image.new("RGB", (TILE[0] * 3, TILE[1] * len(eps)))
    c = None
    for r, ep in enumerate(eps):
        j = meta["episode_index"].index(ep)
        url = base + f"videos/{CAM}/chunk-{meta[f'videos/{CAM}/chunk_index'][j]:03d}/file-{meta[f'videos/{CAM}/file_index'][j]:03d}.mp4"
        if c is None or c.name != url:
            c = av.open(url)
            v = c.streams.video[0]
        t0, t1 = meta[f"videos/{CAM}/from_timestamp"][j], meta[f"videos/{CAM}/to_timestamp"][j]
        last = max(t0, t1 - 1 / v.average_rate)
        for k, t in enumerate((t0, (t0 + last) / 2, last)):
            img = frame_at(c, v, t).resize(TILE)
            ImageDraw.Draw(img).text((4, 4), f"{'FLAGGED ' if ep in bad else ''}ep {ep} ({meta['length'][j]} fr) {('start', 'mid', 'end')[k]}", fill=(255, 0, 0))
            sheet.paste(img, (k * TILE[0], r * TILE[1]))
    out = ROOT / "docs" / (f"{name}_ep{'_'.join(map(str, only))}.jpg" if only else f"{name}_flagged_frames.jpg")
    sheet.save(out, quality=80)
    print(out.relative_to(ROOT), eps)


if __name__ == "__main__":
    main(sys.argv[1], [int(e) for e in sys.argv[2].split(",")] if len(sys.argv) > 2 else None)
