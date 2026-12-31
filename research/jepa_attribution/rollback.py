"""Rebuild the exact round-start experiment tree in a new, isolated directory only."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from .audit import HERE,LOG,sha,receipt

SIZE = 26360
BEFORE = '05830c365129bb59116a19b835e0f8f1099358ee0d729e826f7aba97efd0a771'


def restore(dst):
    with LOG.open('rb') as f:
        initial = f.read(SIZE)
    if hashlib.sha256(initial).hexdigest()!=BEFORE:
        raise ValueError('wrong starting log')
    rows = json.loads(initial.splitlines()[-1])['artifacts']
    expected = {row['name']:row['sha256'] for row in rows}
    expected[LOG.name] = BEFORE
    if len(expected)!=12 or any(Path(n).name!=n for n in expected):
        raise ValueError('invalid old inventory')
    dst.mkdir(exist_ok=False)
    for name,digest in expected.items():
        blob = initial if name==LOG.name else (HERE/name).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=digest:
            raise ValueError(name)
        with (dst/name).open('xb') as f:
            f.write(blob)
        info = receipt(dst/name)
        print(name,'expected',digest,'restored',info['sha256'],'bytes',info['bytes'],'first',info['first'])
    actual = {p.name:sha(p) for p in dst.iterdir()}
    if actual!=expected:
        raise IOError('restored copy is different')
    print('BYTE IDENTICAL:',len(actual),'files including original 26360-byte audit prefix')


if __name__=='__main__':
    if sys.argv[1:]==['--export']:
        restore(HERE/'round_start')
    elif sys.argv[1:]:
        raise SystemExit('no arguments for a temporary verification, --export for a new copy')
    else:
        with tempfile.TemporaryDirectory(dir=HERE,prefix='check-restore-') as root:
            restore(Path(root)/'snapshot')
