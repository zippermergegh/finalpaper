"""Train on R1, test on R1 test flights and on 14 flights of routes never seen in training."""
import sys

import numpy as np

import data
from data import FULL, NO_GNSS
from models import DETERMINISTIC, fit
from run import Log, best_cfg, confusion, macro_f1, window_split

NEW_ROUTES = ("R2", "R3", "R4", "R5", "R6", "R7")
no_heading = [c for c in NO_GNSS if not c.startswith("yaw_")]
INPUTS = {"full": FULL, "no_gnss": NO_GNSS, "no_gnss no heading": no_heading}

log = Log("transfer")
for name in sys.argv[1:] or ("RF", "SVM"):
    for tag, ch in INPUTS.items():
        X, y, fid = data.windows(ch)
        X2, y2, _ = data.windows(ch, routes=NEW_ROUTES)
        XX, yy = np.concatenate([X, X2]), np.concatenate([y, y2])
        for k in range(5):
            cfg = best_cfg(Log(f"tune_{name}"), name, tag.split()[0], k)
            tr, va, te = window_split(y, fid, k)
            both = np.concatenate([te, np.arange(len(y), len(yy))])
            for s in [0] if name in DETERMINISTIC else range(3):
                key = f"{tag}/{name}/{k}/{s}"
                if key in log.done:
                    continue
                _, p, _ = fit(name, cfg, XX, yy, tr, va, both, s)
                cms = [confusion(yy[both][i], p[i]) for i in (slice(len(te)), slice(len(te), None))]
                log.add(dict(key=key, model=name, split=k, seed=s, cm1=cms[0].tolist(), cm_new=cms[1].tolist()))
                print(key, *(f"{macro_f1(c):.4f}" for c in cms), flush=True)
