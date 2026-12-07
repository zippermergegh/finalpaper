"""Dataset figures: a labeled flight, and why the velocity must be rotated."""
import numpy as np

from data import CLASSES, FIGURES, label, load_flights
from style import BLUE, COL, INK, MUTED, ORANGE, PAGE, REGIME, plt

FLIGHT = 234


def strip(ax, f, y):
    """Colored band of regimes along the top panel, named in the figure legend."""
    b = np.r_[0, np.flatnonzero(np.diff(y)) + 1, len(y) - 1]
    for s, e in zip(b[:-1], b[1:]):
        ax.axvspan(f.t[s], f.t[e], color=REGIME[y[s]], lw=0)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


f = load_flights()[FLIGHT]
y = label(f)

fig, ax = plt.subplots(4, 1, figsize=(PAGE, 3.3), sharex=True,
                       gridspec_kw=dict(height_ratios=[0.22, 1, 1, 1], hspace=0.18))
strip(ax[0], f, y)
for a, col, name in zip(ax[1:], ["height", "vh", "yaw_rate"],
                        ["Height (m)", "Speed (m/s)", "Yaw rate (rad/s)"]):
    a.plot(f.t, f[col], color=INK, lw=1)
    a.set_ylabel(name)
fig.align_ylabels(ax[1:])
ax[-1].set_xlabel("Time (s)")
ax[-1].set_xlim(f.t.iloc[0], f.t.iloc[-1])
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in REGIME], CLASSES, ncol=5,
           loc="upper center", bbox_to_anchor=(0.5, 0.98), handlelength=1, handleheight=1)
fig.savefig(FIGURES / "flight.pdf")
fig.savefig(FIGURES / "flight.png", dpi=130)

fig, a = plt.subplots(figsize=(COL, 1.9))
a.plot(f.t, f.vz_b, color=ORANGE, lw=1, label="Logged (body frame)")
a.plot(f.t, f.vz, color=BLUE, lw=1.2, label="Rotated (world frame)")
a.axhline(0, color=MUTED, lw=0.5)
a.set(xlabel="Time (s)", ylabel="Vertical velocity (m/s)", xlim=(f.t.iloc[0], f.t.iloc[-1]))
a.legend(loc="lower left", ncol=1)
fig.savefig(FIGURES / "frame.pdf")
fig.savefig(FIGURES / "frame.png", dpi=130)
