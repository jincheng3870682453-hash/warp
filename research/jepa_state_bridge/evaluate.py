"""Repair the missing target-encoder import in locked experiment.evaluate; do not re-fit."""
import sys
import json
from . import experiment, worlds, study
from .audit import HERE, sha, pin

# The locked evaluator still calls codes(m, pos, True) for target-only frames.
# The preflight switch to paired_codes for observations missed this import.
def main(*seeds):
    study.check()
    receipt=dict(lock=sha(study.LOCK),runner=sha(HERE/'evaluate.py'),
        defect='NameError: codes in experiment.evaluate; aborted before first score',
        repair='bind experiment.codes to worlds.codes (locked); score targets only',
        scope='no changes to training, splits, forward path, controls, metrics or gates')
    pin(HERE/'repair.json',(json.dumps(receipt,indent=2)+'\n').encode())
    experiment.codes=worlds.codes
    study.setup()
    for i in (map(int,seeds) if seeds else range(3)):
        experiment.evaluate(i)
    study.check()


if __name__=='__main__':
    main(*sys.argv[1:])
