"""Executable final verification; commands run in child processes, with stdout/stderr separate."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import hashlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
VERIFY=HERE/'verification.jsonl'
MODULE='research.jepa_env_loop.'


def append(row):
    with VERIFY.open('a',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with VERIFY.open('rb') as f:
        first=f.readline().decode().strip()
    if not first:
        raise IOError('empty verification')
    return first


def verify(record=False):
    if record and VERIFY.exists():
        raise FileExistsError('refusing to alter a prior verification')
    if record:
        print(append(dict(kind='run',cwd=str(ROOT),worker='local Python subprocess',provider='PyTorch',
                          method='delayed visual feedback, real video replay',bindings={
                          k:'<not supplied>' for k in ('PARENT_PATH','PARENT_SHA256','NEXT_REVISION','CANDIDATE_PATH')})))
    commands=[['unittest','-v',MODULE+'test_loop',MODULE+'test_replay',MODULE+'test_online'],
              [MODULE+'experiment','check'],[MODULE+'rollback'],[MODULE+'online','--h','1']]
    for args in commands:
        cmd=[sys.executable,'-B','-u','-m',*args]
        r=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,PYTHONIOENCODING='utf-8'),
                         capture_output=True,encoding='utf8')
        item=dict(kind='command',argv=cmd,stdout=r.stdout,stderr=r.stderr,exit_code=r.returncode)
        if record:
            append(item)
        print(subprocess.list2cmdline(cmd),'exit',r.returncode,flush=True)
        print(r.stdout+r.stderr,flush=True)
        r.check_returncode()
    if not record and VERIFY.exists():
        rows=[json.loads(q) for q in VERIFY.read_text('utf8').splitlines()]
        files=[q for q in rows if q['kind'] in ('artifact','source')]
        for meta in files:
            p=ROOT/meta['path']
            b=p.read_bytes()
            if len(b)!=meta['bytes'] or hashlib.sha256(b).hexdigest()!=meta['sha256']:
                raise ValueError('hash mismatch '+meta['path'])
        print('validated',len(files),'listed files')
    print('PASS')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--record',action='store_true')
    verify(ap.parse_args().record)
