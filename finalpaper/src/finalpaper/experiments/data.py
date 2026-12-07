"""Load the CMU Matrice 100 flights, build regime labels, cut windows."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent          # src/finalpaper/experiments
ROOT = HERE.parents[2]                          # the finalpaper uv project
DATA = ROOT.parent / "data"                     # repository-root data folder
RESULTS = HERE / "results"
FIGURES = ROOT / "paper" / "figures"

HZ = 10
STRIDE = 5
CLASSES = ["IDLE/HOVER", "ASCEND", "DESCEND", "TURN", "HMSL"]
THRESH = dict(vz=0.5, vh=1.0, yaw=0.3)  # m/s, m/s, rad/s

# Channels grouped by where they come from.
GROUPS = {
    "velocity": ["vx_b", "vy_b", "vz_b", "vh", "vz"],
    "height": ["height"],
    "attitude": ["roll", "pitch", "yaw_sin", "yaw_cos"],
    "gyro": ["p", "q", "r"],
    "accel": ["ax", "ay", "az"],
    "power": ["volt", "curr"],
    "wind": ["wind", "wind_sin", "wind_cos"],
}
FULL = [c for g in GROUPS.values() for c in g]
NO_GNSS = [c for g in ("attitude", "gyro", "accel", "power", "wind") for c in GROUPS[g]]


def _smooth(x, n):
    """Centered moving average with edge padding."""
    pad = n // 2
    return np.convolve(np.pad(x, pad, mode="edge"), np.ones(n) / n, "valid")[: len(x)]


@lru_cache(maxsize=2)
def load_flights(routes=("R1",)):
    """One 10 Hz table per flight on the given routes, as {flight id: DataFrame}."""
    df = pd.read_csv(DATA / "flights.csv", low_memory=False)
    out = {}
    for fid, g in df[df.route.isin(routes)].groupby("flight"):
        rot = Rotation.from_quat(g[[f"orientation_{c}" for c in "xyzw"]].to_numpy())
        body = g[["velocity_x", "velocity_y", "velocity_z"]].to_numpy()
        world = rot.apply(body)  # the logged velocity is in the body frame
        yaw, pitch, roll = rot.as_euler("ZYX").T
        wa = np.radians(g.wind_angle.to_numpy())
        raw = {
            "vx_b": body[:, 0], "vy_b": body[:, 1], "vz_b": body[:, 2],
            "vh": np.hypot(world[:, 0], world[:, 1]), "vz": world[:, 2],
            "height": g.position_z.to_numpy() - g.position_z.iloc[0],
            "roll": roll, "pitch": pitch, "yaw": np.unwrap(yaw),
            "p": g.angular_x, "q": g.angular_y, "r": g.angular_z,
            "ax": g.linear_acceleration_x, "ay": g.linear_acceleration_y,
            "az": g.linear_acceleration_z,
            "volt": g.battery_voltage, "curr": g.battery_current,
            "wind": g.wind_speed, "wind_sin": np.sin(wa), "wind_cos": np.cos(wa),
            "lat": g.position_y, "lon": g.position_x, "alt": g.position_z,
        }
        t = g.time.to_numpy()
        grid = np.arange(t[0], t[-1], 1 / HZ)
        f = pd.DataFrame({k: np.interp(grid, t, np.asarray(v)) for k, v in raw.items()})
        f["yaw_sin"], f["yaw_cos"] = np.sin(f.yaw), np.cos(f.yaw)
        f["yaw_rate"] = np.gradient(_smooth(f.yaw.to_numpy(), 5)) * HZ
        f.insert(0, "t", grid)
        f.attrs.update(speed=g.speed.iloc[0], payload=g.payload.iloc[0], altitude=g.altitude.iloc[0])
        out[int(fid)] = f
    return out


def label(f, scale=1.0, smooth_s=1.0):
    """Rule-based regime for every sample of one flight."""
    n = int(smooth_s * HZ) | 1
    vz, vh = _smooth(f.vz.to_numpy(), n), _smooth(f.vh.to_numpy(), n)
    yr = np.abs(_smooth(f.yaw_rate.to_numpy(), n))
    y = np.zeros(len(f), dtype=np.int64)
    y[vz > THRESH["vz"] * scale] = 1
    y[vz < -THRESH["vz"] * scale] = 2
    y[vh > THRESH["vh"] * scale] = 4
    y[(yr > THRESH["yaw"] * scale) & (vh <= THRESH["vh"] * scale)] = 3
    return y


def windows(channels, length_s=3.0, scale=1.0, stride=STRIDE, routes=("R1",)):
    """Windows X [n, steps, channels], center label y, flight id per window."""
    w = int(length_s * HZ)
    X, Y, F = [], [], []
    for fid, f in load_flights(routes).items():
        a, y = f[channels].to_numpy(np.float32), label(f, scale)
        # Same label positions for every window length up to 5 s.
        centers = np.arange(25, len(f) - 25, stride)
        X.append(a[centers[:, None] + np.arange(w)[None] - w // 2])
        Y.append(y[centers])
        F.append(np.full(len(centers), fid))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(F)


def stats_features(X):
    """Mean, std, min, max and slope of every channel in every window."""
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = np.einsum("nwc,w->nc", X, t.astype(np.float32)) / (t**2).sum() * HZ
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1), slope], 1).astype(np.float32)


def splits(n_splits=5, seed=0):
    """Flight-level folds: each flight is in exactly one test set."""
    ids = np.array(sorted(load_flights()))
    folds = np.array_split(np.random.default_rng(seed).permutation(ids), n_splits)
    for k in range(n_splits):
        rest = np.concatenate([folds[j] for j in range(n_splits) if j != k])
        rest = np.random.default_rng(100 + k).permutation(rest)
        yield rest[27:], rest[:27], folds[k]
