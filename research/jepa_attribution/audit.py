"""Append command outcomes, source and artifact receipts; never change live weights."""
import datetime
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = HERE / 'verification.jsonl'
MAN = HERE / 'MANIFEST.md'
SOURCES = [ROOT/'mjepa'/f'{k}.py' for k in ['core','world']] + [
    ROOT/f'results/solve_v2/wide_s{i}.pt' for i in range(3)] + [ROOT/'research/jepa_state_bridge/bridge.py',
    *[ROOT/f'research/jepa_state_bridge/bridge_s{i}.pt' for i in range(3)],
    *[ROOT/f'research/jepa_env_loop/{n}.npz' for n in ['cups_open','coffee','fresh_screw_driver','fresh_towel']]]
MOD = 'research.jepa_attribution.'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(p):
    b = p.read_bytes()
    line = b.partition(b'\n')[0]
    binary = p.suffix in ('.pt','.npz','.png')
    return dict(path=p.relative_to(ROOT).as_posix(), name=p.name, bytes=len(b),
                sha256=hashlib.sha256(b).hexdigest(), first=line[:12].hex() if binary
                else line.decode('utf-8').rstrip('\r')[:150],
                first_n=len(line), first_sha256=hashlib.sha256(line).hexdigest())


def append(d):
    d['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    raw = (json.dumps(d, ensure_ascii=False,allow_nan=False)+'\n').encode()
    with LOG.open('ab') as f:
        f.write(raw)
    with LOG.open('rb') as f:
        tag = json.loads(f.readline())['kind']
        f.seek(-len(raw), 2)
        if f.read()!=raw:
            raise IOError('record readback')
    print('Read back', LOG.name, tag, LOG.stat().st_size, sha(LOG), flush=True)


def files():
    return sorted(p for p in HERE.iterdir() if p.is_file() and p!=LOG)


def execute(cmd):
    env = dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
               CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    p = subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,encoding='utf-8',errors='replace')
    print(p.stdout,end='')
    print(p.stderr,end='',file=sys.stderr)
    append(dict(kind='run',cwd=str(ROOT),cmd=cmd,stdout=p.stdout,stderr=p.stderr,
                exit=p.returncode,artifacts=[receipt(x) for x in files()],
                sources=[receipt(x) for x in SOURCES]))
    return p.returncode


def pin(path,raw):
    if not path.exists():
        with path.open('xb') as f:
            f.write(raw)
    if path.read_bytes()!=raw:
        raise FileExistsError(str(path))
    print(path.name,path.stat().st_size,sha(path))


def diff():
    parts=[]
    for p in sorted(HERE.glob('*.py'))+[HERE/'README.md',*sorted(HERE.glob('*lock.json'))]:
        n=p.relative_to(ROOT).as_posix()
        parts.append(f'diff --git a/{n} b/{n}\nnew file mode 100644\n')
        parts.extend(difflib.unified_diff([],p.read_text('utf-8').splitlines(True),
                                          fromfile='/dev/null',tofile='b/'+n))
    dst=HERE/'changes.diff'
    pin(dst,''.join(parts).encode())
    return execute(['git','apply','--reverse','--check','--whitespace=nowarn',str(dst)])


def manifest():
    rows = ['# JEPA 误差归因 · 原件与产物读回','','相对 G:\\JPEA。二进制为首行前 12 字节十六进制。完整首行长度与哈希见 verification.jsonl。清单和记录自身以最终回执为准。','',
            '|角色|文件|字节|SHA-256|首行|','|---|---|---:|---|---|']
    for p in SOURCES+files():
        if p==MAN:
            continue
        r=receipt(p)
        h=r['first'].replace('|','&#124;')
        role='源' if p in SOURCES else '新增'
        rows.append(f"|{role}|[{p.name}](../../{r['path']})|{r['bytes']}|{r['sha256']}|{h}|")
    pin(MAN,('\n'.join(rows)+'\n').encode())
    append(dict(kind='manifest',command=sys.argv,exit=0,stdout=str(receipt(MAN)),stderr='',
                artifacts=[receipt(x) for x in files()],sources=[receipt(x) for x in SOURCES]))


def main(task,*argv):
    if task=='diff':
        return diff()
    if task=='manifest':
        manifest()
        return 0
    if task=='import':
        item=json.load(sys.stdin)
        append(dict(kind='setup',**item))
        return 0
    if task not in ('study','verify','rollback','test_error','demo','figure','independent','challenge','evaluate','ablation','real','extra','analysis','reproduce','calibrate','stress','limits','trial'):
        raise ValueError(task)
    return execute([sys.executable,'-B','-m',MOD+task,*argv])


if __name__=='__main__':
    sys.exit(main(*sys.argv[1:]))
