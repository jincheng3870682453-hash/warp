"""Execute one research module; append actual streams, return code and on-disk receipts."""
import datetime
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .corpus import HERE, ROOT, sha

LOG = HERE / 'verification.jsonl'
MANIFEST = HERE / 'MANIFEST.md'


def receipt(p):
    with p.open("rb") as src:
        head = src.readline()
    binary = p.suffix in (".pt", ".npz")
    return dict(name=p.name, path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size,
                sha256=sha(p), first=head[:12].hex() if binary else head.decode().rstrip("\r\n"),
                first_bytes=len(head), first_sha256=hashlib.sha256(head).hexdigest())


def files():
    return [p for p in sorted(HERE.iterdir()) if p.is_file() and p != LOG]


def append(row):
    row['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    raw = (json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode()
    with LOG.open("ab") as f:
        f.write(raw)
    with LOG.open("rb") as f:
        first = json.loads(f.readline())
        f.seek(-len(raw), 2)
        if f.read() != raw:
            raise IOError("verification append did not round-trip")
    print("record", LOG.name, "first", first["kind"], "bytes", LOG.stat().st_size,
          "sha256", sha(LOG), flush=True)


def diff():
    parts = []
    source = sorted(HERE.glob("*.py"))+[HERE/"README.md"]
    for p in source:
        name = p.relative_to(ROOT).as_posix()
        parts.append(f"diff --git a/{name} b/{name}\nnew file mode 100644\n")
        parts.extend(difflib.unified_diff([],p.read_text("utf-8").splitlines(True),
                                          fromfile="/dev/null",tofile="b/"+name))
    path = HERE/"changes.diff"
    raw = "".join(parts).encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if path.read_bytes()!=raw:
        raise ValueError("patch mismatch")
    cmd = ["git","apply","--reverse","--check","--whitespace=nowarn",str(path)]
    out = subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
    print("patch",len(source),receipt(path),out.returncode,out.stdout,out.stderr)
    append(dict(kind="patch",command=cmd,exit=out.returncode,stdout=out.stdout,stderr=out.stderr,
                artifacts=[receipt(p) for p in [*source,path]]))
    return out.returncode


def manifest():
    rows = []
    for p in files():
        if p != MANIFEST:
            rows.append(dict(role="artifact", **receipt(p)))
    sources = set(json.loads((HERE/'lock.json').read_bytes())['sources'])
    sources.update(json.loads((HERE/'diagnostics.json').read_bytes())['sources'])
    sources.update(json.loads((HERE/'replay_lock.json').read_bytes())['sources'])
    for name in sorted(sources):
        rows.append(dict(role="source", **receipt(ROOT / name)))
    header = ["# 反馈表征实验：原件与副本读回",
              "", "相对 G:\\JPEA。二进制文件列首行前 12 字节的 hex，完整首行字节数及其 SHA-256 见 verification.jsonl。清单及记录自身的最终指纹在交付消息中。",
              "", "|角色|文件路径|字节|SHA-256|首行|", "|---|---|---:|---|---|"]
    body = header + ["|{role}|{path}|{bytes}|{sha256}|{first}|".format(**dict(r, first=r["first"].replace("|","&#124;"))) for r in rows]
    raw = ("\n".join(body)+"\n").encode()
    if MANIFEST.exists() and MANIFEST.read_bytes() != raw:
        raise FileExistsError("refusing to replace manifest")
    if not MANIFEST.exists():
        MANIFEST.write_bytes(raw)
    record = receipt(MANIFEST)
    print("manifest", record, flush=True)
    append(dict(kind="manifest", command=sys.argv, artifacts=rows+[record]))


def run(args):
    if not args or args[0] not in {"corpus","trial","probe","verify","rollback","test_trial",
                                    "benchmark","followup","demo","sanity","rehearse"}:
        raise ValueError("specify an experiment module")
    env = dict(os.environ, PYTHONIOENCODING='utf-8', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    command = [sys.executable, '-B', '-m', __package__ + '.' + args[0], *args[1:]]
    out = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
                         errors='replace', env=env)
    print(out.stdout, end='', flush=True)
    print(out.stderr, end='', file=sys.stderr, flush=True)
    append(dict(kind="run", command=command, exit=out.returncode, stdout=out.stdout,
                stderr=out.stderr, cwd=str(ROOT), artifacts=[receipt(p) for p in files()]))
    return out.returncode


if __name__ == "__main__":
    if sys.argv[1:] == ["diff"]:
        sys.exit(diff())
    elif sys.argv[1:] == ['manifest']:
        manifest()
    else:
        sys.exit(run(sys.argv[1:]))
