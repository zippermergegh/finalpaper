"""Run experiments. Every finished run is one JSON line, so stages can resume.

    python run.py tune main
    python run.py ablate --models RF SVM
"""
import argparse
import json
import time

import numpy as np

import data
from data import FULL, GROUPS, NO_GNSS, RESULTS
from models import DETERMINISTIC, MODELS, fit, sample_configs

SETS = {"full": FULL, "no_gnss": NO_GNSS}
SEEDS = range(5)


def confusion(y, p):
    return np.bincount(y * 5 + p, minlength=25).reshape(5, 5)


def macro_f1(cm):
    return float(np.mean(2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)))


def vote(pred, fid, width):
    """Centered majority vote over consecutive windows of the same flight."""
    out = pred.copy()
    for f in np.unique(fid):
        i = np.flatnonzero(fid == f)
        p = np.pad(pred[i], width // 2, mode="edge")
        counts = np.stack([np.convolve(p == c, np.ones(width), "valid") for c in range(5)], 1)
        keep = counts[np.arange(len(i)), pred[i]] == counts.max(1)  # ties keep the prediction
        out[i] = np.where(keep, pred[i], counts.argmax(1))
    return out


class Log:
    def __init__(self, name):
        self.path = RESULTS / f"{name}.jsonl"
        self.rows = [json.loads(s) for s in self.path.read_text().splitlines()] if self.path.exists() else []
        self.done = {r["key"] for r in self.rows}

    def add(self, row):
        self.rows.append(row)
        self.done.add(row["key"])
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def window_split(y, fid, k, mode="flight"):
    tr, va, te = list(data.splits())[k]
    if mode == "flight":
        return [np.flatnonzero(np.isin(fid, s)) for s in (tr, va, te)]
    # "random": same set sizes, but neighboring windows can land in different sets
    perm = np.random.default_rng(k).permutation(len(y))
    n = [np.isin(fid, s).sum() for s in (tr, va, te)]
    return np.split(perm, np.cumsum(n)[:2])


def evaluate(log, key, name, cfg, X, y, fid, k, seed, mode="flight", **kw):
    if key in log.done:
        return
    tr, va, te = window_split(y, fid, k, mode)
    t0 = time.time()
    pv, pt, info = fit(name, cfg, X, y, tr, va, te, seed, **kw)
    row = dict(key=key, model=name, split=k, seed=seed, cfg=cfg, time=round(time.time() - t0, 1), **info)
    for w in (1, 3, 5):
        # The vote only makes sense when a flight's windows stay together.
        if w == 1 or mode == "flight":
            row[f"val{w}"] = macro_f1(confusion(y[va], vote(pv, fid[va], w)))
            row[f"cm{w}"] = confusion(y[te], vote(pt, fid[te], w)).tolist()
    log.add(row)
    print(key, f"val {row['val1']:.4f} test {macro_f1(np.array(row['cm1'])):.4f} {row['time']}s", flush=True)


def best_cfg(log, name, inputs, k):
    rows = [r for r in log.rows if r["model"] == name and r["split"] == k and r["key"].startswith(inputs + "/")]
    return max(rows, key=lambda r: r["val1"])["cfg"]


def tune(models):
    for name in models:
        log = Log(f"tune_{name}")
        for inputs, ch in SETS.items():
            X, y, fid = data.windows(ch)
            for k in range(5):
                tr, va, _ = window_split(y, fid, k)
                for j, cfg in enumerate(sample_configs(name)):
                    key = f"{inputs}/{name}/{k}/{j}"
                    if key in log.done:
                        continue
                    t0 = time.time()
                    # The test set is never touched here.
                    pv, _, _ = fit(name, cfg, X, y, tr, va, va, 0)
                    log.add(dict(key=key, model=name, split=k, cfg=cfg, val1=macro_f1(confusion(y[va], pv)),
                                 time=round(time.time() - t0, 1)))
                    print(key, log.rows[-1]["val1"], log.rows[-1]["time"], flush=True)


def main(models):
    for name in models:
        tlog, log = Log(f"tune_{name}"), Log(f"main_{name}")
        for inputs, ch in SETS.items():
            X, y, fid = data.windows(ch)
            for k in range(5):
                cfg = best_cfg(tlog, name, inputs, k)
                for s in [0] if name in DETERMINISTIC else SEEDS:
                    evaluate(log, f"{inputs}/{name}/{k}/{s}", name, cfg, X, y, fid, k, s)


def ablate(models):
    drop = lambda *g: [c for n, cs in GROUPS.items() if n not in g for c in cs]
    sensors = {
        "full": FULL,
        "no velocity": drop("velocity"),
        "no gyro": drop("velocity", "height", "gyro"),
        "no power": drop("velocity", "height", "power"),
        "no attitude": drop("velocity", "height", "attitude"),
        "gyro+accel": GROUPS["gyro"] + GROUPS["accel"],
        "power only": GROUPS["power"],
    }
    for name in models:
        tlog, log = Log(f"tune_{name}"), Log(f"ablate_{name}")

        def go(tag, inputs="no_gnss", ch=NO_GNSS, win=3.0, scale=1.0, **kw):
            X, y, fid = data.windows(ch, win, scale)
            for k in range(5):
                for s in [0] if name in DETERMINISTIC else range(3):
                    evaluate(log, f"{tag}/{k}/{s}", name, best_cfg(tlog, name, inputs, k), X, y, fid, k, s, **kw)

        go("base")  # 3 s window, no GNSS, default thresholds, weighted loss, flight-level split
        for w in (1.0, 2.0, 4.0, 5.0):
            go(f"window={w:g}", win=w)
        for tag, ch in sensors.items():
            go(f"sensors={tag}", "full" if tag == "full" else "no_gnss", ch)
        for sc in (0.5, 0.75, 1.25, 1.5):
            go(f"threshold={sc:g}", scale=sc)
        go("unweighted", weighted=False)
        go("random split", mode="random")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=["tune", "main", "ablate"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for st in a.stages:
        globals()[st](a.models)
