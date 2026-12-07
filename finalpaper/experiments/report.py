"""Turn result files into LaTeX tables and figures for the paper."""
import json

import numpy as np
from scipy import stats

from data import CLASSES, FIGURES, NO_GNSS, RESULTS, ROOT
from run import macro_f1
from style import BLUE, COL, GRID, INK, MUTED, ORANGE, PAGE, plt

TABLES = ROOT / "paper" / "tables"
NAMES = {"LogReg": "Logistic regression", "RF": "Random forest", "SVM": "SVM (RBF kernel)"}


def rows(name):
    p = RESULTS / f"{name}.jsonl"
    return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []


def pick(rs, prefix):
    return [r for r in rs if r["key"].startswith(prefix + "/")]


def cm_of(r, width=None):
    """Test confusion matrix, with the vote width chosen on validation flights."""
    if width is None:
        width = max((w for w in (1, 3, 5) if f"val{w}" in r), key=lambda w: r[f"val{w}"])
    return np.array(r[f"cm{width}"])


def accuracy(cm):
    return np.trace(cm) / cm.sum()


def class_f1(cm):
    return 2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))


def per_split(rs, metric, width=None):
    """Average over seeds first: seeds on one split are not independent flights."""
    by = {}
    for r in rs:
        by.setdefault(r["split"], []).append(metric(cm_of(r, width)))
    return np.array([np.mean(by[k], axis=0) for k in sorted(by)])


def ci(x):
    """Mean and 95% t-interval half-width over splits."""
    x = np.asarray(x)
    return x.mean(0), stats.t.ppf(0.975, len(x) - 1) * x.std(0, ddof=1) / np.sqrt(len(x))


def fmt(x, d=3):
    m, h = ci(x)
    return rf"{m:.{d}f} $\pm$ {h:.{d}f}"


def write(name, lines):
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def table_main():
    out, best = [], {}
    for inputs in ("full", "no_gnss"):
        best[inputs] = max(NAMES, key=lambda n: ci(per_split(pick(rows(f"main_{n}"), f"{inputs}/{n}"), macro_f1))[0])
    for n, label in NAMES.items():
        cells = []
        for inputs in ("full", "no_gnss"):
            rs = pick(rows(f"main_{n}"), f"{inputs}/{n}")
            f = fmt(per_split(rs, macro_f1))
            cells += [rf"\textbf{{{f}}}" if best[inputs] == n else f, fmt(per_split(rs, accuracy))]
        t = np.mean([r["time"] for r in rows(f"main_{n}")])
        out.append(f"{label} & " + " & ".join(cells) + f" & {t:.0f} \\\\")
        print(out[-1])
    write("main", out)
    return best


def table_repro(best):
    """Published Palamas et al. numbers next to each model here (all sensors, flight-level split)."""
    turn = lambda cm: class_f1(cm)[3]
    row = lambda label, rs: f"{label} & " + " & ".join(fmt(per_split(rs, m)) for m in (macro_f1, accuracy, turn)) + r" \\"
    out = [r"Palamas \emph{et al.}, as reported & 0.869 & 0.929$^{*}$ & 0.590 \\", r"\midrule"]
    out += [row(label, pick(rows(f"main_{n}"), f"full/{n}")) for n, label in NAMES.items()]
    print(*out, sep="\n")
    write("repro", out)


def table_transfer():
    rs = rows("transfer")
    labels = {"full": "All sensors", "no_gnss": "No GNSS", "no_gnss no heading": "No GNSS, no heading"}
    out = []
    for tag, label in labels.items():
        cells = []
        for n in ("RF", "SVM"):
            q = pick(rs, f"{tag}/{n}")
            for c in ("cm1", "cm_new"):
                cells.append(fmt([np.mean([macro_f1(np.array(r[c])) for r in q if r["split"] == k]) for k in range(5)]))
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
    print(*out, sep="\n")
    write("transfer", out)


def table_classes(best):
    b = [per_split(pick(rows(f"main_{best[i]}"), f"{i}/{best[i]}"), class_f1) for i in ("full", "no_gnss")]
    pal = [0.950, 0.937, 0.884, 0.590, 0.983]
    out = []
    for c, name in enumerate(CLASSES):
        out.append(f"{name} & {pal[c]:.3f} & {fmt(b[0][:, c])} & {fmt(b[1][:, c])} \\\\")
    print(*out, sep="\n")
    write("classes", out)


def fig_confusion(best):
    n = best["no_gnss"]
    cm = sum(cm_of(r) for r in pick(rows(f"main_{n}"), f"no_gnss/{n}"))
    p = cm / cm.sum(1, keepdims=True) * 100
    fig, a = plt.subplots(figsize=(COL, 2.7))
    a.imshow(p, cmap="Blues", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            a.text(j, i, f"{p[i, j]:.1f}", ha="center", va="center", color="white" if p[i, j] > 55 else INK, fontsize=8)
    short = ["IDLE", "ASC", "DESC", "TURN", "HMSL"]
    a.set_xticks(range(5), short)
    a.set_yticks(range(5), short)
    a.set(xlabel="Predicted regime", ylabel="True regime")
    a.grid(False)
    a.spines[:].set_visible(False)
    a.tick_params(length=0)
    fig.savefig(FIGURES / "confusion.pdf")
    fig.savefig(FIGURES / "confusion.png", dpi=130)


def fig_ablation(models):
    series = {m: rows(f"ablate_{m}") for m in models}
    colors = [BLUE, ORANGE]
    fig, ax = plt.subplots(1, 2, figsize=(PAGE, 2.1), gridspec_kw=dict(wspace=0.22))
    panels = [("Window length (s)", "window", [1, 2, 3, 4, 5], 3),
              ("Label threshold scale", "threshold", [0.5, 0.75, 1, 1.25, 1.5], 1)]
    for a, (xl, tag, xs, base) in zip(ax, panels):
        for (m, rs), c in zip(series.items(), colors):
            st = [ci(per_split(pick(rs, "base" if x == base else f"{tag}={x:g}"), macro_f1, 1)) for x in xs]
            a.errorbar(xs, [s[0] for s in st], [s[1] for s in st], color=c, lw=1.5, marker="o", ms=4,
                       capsize=2, elinewidth=0.8, label=NAMES[m])
        a.set(xlabel=xl, ylabel="Macro-F1", xticks=xs)
    ax[0].legend(loc="lower right")
    fig.savefig(FIGURES / "ablation.pdf")
    fig.savefig(FIGURES / "ablation.png", dpi=130)


def table_ablation(models):
    labels = [("base", "Baseline (no GNSS, weighted, 3 s)"), ("sensors=full", "Add velocity and height"),
              ("sensors=no velocity", "Add height only"), ("sensors=no gyro", "Remove gyroscope"),
              ("sensors=no attitude", "Remove attitude"), ("sensors=no power", "Remove battery power"),
              ("sensors=gyro+accel", "Gyroscope and accelerometer only"), ("sensors=power only", "Battery power only"),
              ("unweighted", "No class weights"), ("random split", "Random window split")]
    out = []
    for tag, label in labels:
        out.append(f"{label} & " + " & ".join(
            fmt(per_split(pick(rows(f"ablate_{m}"), tag), macro_f1, 1)) for m in models) + " \\\\")
    base = {m: pick(rows(f"ablate_{m}"), "base") for m in models}
    for w in (3, 5):
        out.append(f"Majority vote over {w} windows & " + " & ".join(
            fmt(per_split(base[m], macro_f1, w)) for m in models) + " \\\\")
    print(*out, sep="\n")
    write("ablation", out)


if __name__ == "__main__":
    best = table_main()
    print(best)
    table_repro(best)
    table_classes(best)
    table_transfer()
    fig_confusion(best)
    ab = [p.stem.replace("ablate_", "") for p in sorted(RESULTS.glob("ablate_*.jsonl"))]
    if ab:
        fig_ablation(ab)
        table_ablation(ab)
