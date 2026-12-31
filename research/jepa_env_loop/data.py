"""Ingest only silent ALOHA cam_high episodes, at native timestamps, for local experiments."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.request
import numpy as np

HERE = Path(__file__).resolve().parent
SPECS = {
    'cups_open': ('fc9f40db2aba836a3005f7908652b85aa2a2c6e1', 50, 400),
    'coffee': ('7da22eb685a613a28bcc58aa0bf7d1094578234a', 24, 1100),
}
CAM = 'observation.images.cam_high'
SHA = lambda b: hashlib.sha256(b).hexdigest()


def fetch(url, limit):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'JEPA-replay/1.0'})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read(limit + 1)
            if len(body) > limit:
                raise ValueError('download cap exceeded')
            return body
        except OSError as exc:
            print(f'request {url}: attempt {attempt+1}: {type(exc).__name__} '
                  f'{getattr(exc, "code", "")}', flush=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def write_once(p, data):
    if p.exists():
        if p.read_bytes() != data:
            raise FileExistsError(p)
    else:
        with p.open('xb') as f:
            f.write(data)
    if SHA(p.read_bytes()) != SHA(data):
        raise IOError(p)


def prepare(name):
    rev, count, n = SPECS[name]
    repo = 'lerobot/aloha_static_' + name
    base = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/'
    folder = 'videos/chunk-000/' + CAM
    info = json.loads(fetch(base + 'meta/info.json', 2_000_000))
    vf = info['features'][CAM]['video_info']
    if info['fps'] != 50 or vf['has_audio'] or vf['video.fps'] != 50:
        raise ValueError('require silent 50 fps video')
    episodes = [json.loads(b) for b in fetch(base + 'meta/episodes.jsonl', 2_000_000).splitlines()]
    entries = json.loads(fetch(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}/{folder}', 2_000_000))
    bypath = {e['path']: e for e in entries}
    manifest = []
    for i in range(count):
        path = f'{folder}/episode_{i:06d}.mp4'
        e = bypath[path]
        if (episodes[i]['episode_index'] != i or episodes[i]['length'] != n or
                not re.fullmatch('[0-9a-f]{64}', e['lfs']['oid']) or e['size'] > 16_000_000):
            raise ValueError('metadata mismatch')
        manifest.append(dict(episode=i, url=base+path, bytes=e['size'], sha256=e['lfs']['oid']))
    return dict(name=name, repo=repo, revision=rev, length=n, count=count, fps=50,
                task=episodes[0]['tasks'], camera=CAM, files=manifest)


def ingest(meta):
    name, n = meta['name'], meta['length']
    def decode(rec):
        blob = fetch(rec['url'], rec['bytes'])
        if len(blob) != rec['bytes'] or SHA(blob) != rec['sha256']:
            raise ValueError(f"source hash failed: {name}/{rec['episode']}")
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp) / 'input.mp4'
            path.write_bytes(blob)
            args = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-xerror',
                    '-protocol_whitelist','file','-threads','2','-i',str(path),
                    '-map','0:v:0','-an','-sn','-dn','-vf','scale=64:64:flags=area,format=gray',
                    '-fps_mode','passthrough','-threads','1','-f','rawvideo','pipe:1']
            data = subprocess.run(args, check=True, stdout=subprocess.PIPE, timeout=90).stdout
        a = np.frombuffer(data, np.uint8).reshape(n, 64, 64)
        if not np.ptp(a):
            raise ValueError('empty signal')
        return a
    out = np.empty((meta['count'], n, 64, 64), np.uint8)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for i,a in enumerate(pool.map(decode, meta['files'])):
            out[i] = a
            if i % 10 == 9 or i == len(out)-1:
                print(f'{name} {i+1}/{len(out)} verified & decoded', flush=True)
    return out


def read(name):
    p = HERE / (name + '.npz')
    with np.load(p, allow_pickle=False) as z:
        data = z['frames']
    meta = json.loads((HERE/'sources.json').read_text('utf-8'))[name]
    _, c, n = SPECS[name]
    if (data.shape != (c,n,64,64) or data.dtype != np.uint8 or
            SHA(data.tobytes()) != meta['gray_sha256'] or SHA(p.read_bytes()) != meta['archive_sha256']):
        raise ValueError('cache mismatch')
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true', help='download raw dataset episodes pinned by revision')
    args = parser.parse_args()
    manifest = {}
    if args.fetch:
        for name in SPECS:
            p = HERE / (name+'.npz')
            meta = prepare(name)
            if not p.exists():
                frames = ingest(meta)
                with p.open('xb') as handle:
                    np.savez_compressed(handle, frames=frames)
                with np.load(p,allow_pickle=False) as z:
                    np.testing.assert_array_equal(frames,z['frames'])
            else:
                # Never trust an unrelated cache. Require a previously verified manifest.
                frames = read(name)
            meta.update(gray_sha256=SHA(frames.tobytes()), archive_sha256=SHA(p.read_bytes()))
            manifest[name] = meta
        write_once(HERE/'sources.json', (json.dumps(manifest, indent=2)+'\n').encode())
    for name in SPECS:
        x = read(name)
        print(name, x.shape, SHA(x.tobytes()), flush=True)


if __name__ == '__main__':
    main()
