"""Drawing code for the report figures. Every function takes finished tables and returns a matplotlib figure; nothing is calculated here
that is not also in the tables folder (except the example clips, which are read from the audio folder)."""

import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl, soundfile as sf, sys
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, "/voxguard/code")
from vg_labels import NAME, UNIT, GEN, GEN_ORDER, VERSION

B = "/voxguard"
T = f"{B}/tables"
REAL, AIC, INK, MUTE = "#1F5A92", "#D06A12", "#1F2933", "#6B6B6B"
VC = dict(clean="#8A97A3", phone_ideal="#4C86B8", phone_real="#0F2F4E")
VM = dict(clean="o", phone_ideal="s", phone_real="D")
GROUPS = [
    ("frequency", "Frequency clues"),
    ("pitch", "Pitch and voice-quality clues"),
    ("timing", "Timing and breath clues"),
]
DIV = mpl.colors.LinearSegmentedColormap.from_list(
    "ra", ["#1F5A92", "#8FB4D6", "#F7F7F7", "#EDB27A", "#C25E0A"]
)


def strength(a):
    return np.maximum(a, 1 - a)


# ---------------------------------------------------------------- 1 study map
def fig_design(n):
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    ax.set_xlim(-0.6, 100.6)
    ax.set_ylim(1, 52)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, tc=INK):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.0)
        )
        ax.text(x + 1.6, y + h - 2.2, title, fontsize=9, fontweight="bold", color=tc, va="top")
        ax.text(x + 1.6, y + h - 6.4, "\n".join(lines), fontsize=7.6, color=INK, va="top", linespacing=1.38)

    def arrow(a, b):
        ax.add_patch(
            FancyArrowPatch(
                a, b, arrowstyle="-|>", mutation_scale=10, lw=1.1, color=MUTE, shrinkA=0, shrinkB=0
            )
        )

    for x, t in ((0, "STEP 1  Collect"), (35.5, "STEP 2  Phone copies"), (68.5, "STEP 3  Measure")):
        ax.text(x, 51, t, fontsize=9, color=MUTE, va="top")
    box(0, 27, 30, 19.5, "Real people", n["real"], "#EAF1F8", REAL, REAL)
    box(0, 2, 30, 19.5, "AI twins", n["ai"], "#FCF1E6", AIC, "#9A4C08")
    box(35.5, 33.5, 27.5, 13, "Clean copy", n["clean"], "#F4F6F8", VC["clean"])
    box(35.5, 17.7, 27.5, 13, "Ideal phone copy", n["ideal"], "#EAF2F9", VC["phone_ideal"])
    box(35.5, 2, 27.5, 13, "Rough phone copy", n["realistic"], "#E3E9F0", VC["phone_real"])
    box(68.5, 20.5, 31.5, 26, "41 clues per copy", n["clues"], "#FFFFFF", INK)
    box(68.5, 2, 31.5, 14, "Reference set", n["ref"], "#EAF1F8", REAL, REAL)
    ax.add_patch(
        FancyArrowPatch(
            (15, 27),
            (15, 21.5),
            arrowstyle="-|>",
            mutation_scale=10,
            lw=1.1,
            color=MUTE,
            shrinkA=0,
            shrinkB=0,
        )
    )
    ax.text(16.4, 24.2, "same words,\nsame sex", fontsize=7.4, color=MUTE, va="center", linespacing=1.15)
    for y in (36.7, 11.7):
        arrow((30, y), (35.3, y))
    for y in (40, 27.5, 8.5):
        arrow((63, y), (68.3, y if y > 21 else 23.5)) if y != 8.5 else arrow((63, 12.5), (68.3, 21.8))
    return fig


# ---------------------------------------------------------------- 2 one sentence, seen
def spec(ax, x, sr, span=62):
    n = 512 if sr == 16000 else 256
    P, f, t = mpl.mlab.specgram(
        x, NFFT=n, Fs=sr, noverlap=n - int(0.004 * sr), window=np.hanning(n), pad_to=2 * n
    )
    L = 10 * np.log10(P + 1e-14)
    top = np.percentile(L, 99.7)
    ax.imshow(
        L,
        origin="lower",
        aspect="auto",
        extent=[t[0], t[-1], 0, sr / 2000],
        cmap="Greys",
        vmin=top - span,
        vmax=top + 4,
        interpolation="bilinear",
        rasterized=True,
    )


def fig_spectrograms(real_id, ai_id, names):
    import vg_features as vf

    fig, axs = plt.subplots(
        3,
        2,
        figsize=(7.2, 5.0),
        sharex="col",
        sharey="row",
        layout="constrained",
        gridspec_kw=dict(height_ratios=[2, 1.15, 1.15]),
    )
    for j, (c, nm, col) in enumerate(((real_id, names[0], REAL), (ai_id, names[1], AIC))):
        for i, v in enumerate(("clean", "phone_ideal", "phone_real")):
            x, sr = sf.read(f"{B}/audio/{v}/{c}.{'flac' if v == 'clean' else 'wav'}")
            ax = axs[i, j]
            spec(ax, x, sr)
            o, d = vf.measure(x, sr, full=True)
            pb = d["pitch"]
            ax.set_ylim(0, 8 if v == "clean" else 4)
            ax.set_yticks([0, 2, 4, 6, 8] if v == "clean" else [0, 1, 2, 3, 4])
            a2 = ax.twinx()
            f = np.where(pb[2] > 0, pb[2], np.nan)
            a2.plot(pb[1], f, color=col, lw=1.6)
            a2.set_ylim(40, 1000 if v == "clean" else 1000)
            a2.axis("off")
            for u, w in d["d"]["p"]:
                ax.plot(
                    [u, w], [0.12 * (2 if v == "clean" else 1)] * 2, color=col, lw=4, solid_capstyle="butt"
                )
            if i == 0:
                ax.set_title(nm, color=col if col == REAL else "#9A4C08")
            if j == 0:
                ax.set_ylabel(
                    {"clean": "Clean copy", "phone_ideal": "Ideal phone", "phone_real": "Rough phone"}[v]
                    + "\nfrequency (kHz)"
                )
    for ax in axs[-1]:
        ax.set_xlabel("time (s)")
    fig.legend(
        [Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=INK, lw=4)],
        ["pitch line (own scale)", "pause of 0.1 s or more"],
        loc="outside lower center",
        ncols=2,
    )
    return fig


# ---------------------------------------------------------------- 5 every clue
def fig_all_clues(S, order=None, thr=0.10):
    rows = []
    y = 0
    yt, yl, heads = [], [], []
    for g, title in GROUPS:
        s = S[(S.group == g) & (S.version == "clean")].copy()
        s["k"] = (s.auc - 0.5).abs()
        heads.append((y, title))
        y += 1.15
        for c in s.sort_values("k", ascending=False).clue:
            rows.append((c, y))
            yt.append(y)
            yl.append(NAME[c])
            y += 1
        y += 0.55
    fig, ax = plt.subplots(figsize=(7.2, 8.5), layout="constrained")
    ax.axvspan(0.5 - thr, 0.5 + thr, color="#EEF1F4", zorder=0)
    ax.axvline(0.5, color=MUTE, lw=0.9, zorder=1)
    I = S.set_index(["version", "clue"])
    for c, yy in rows:
        for v, dy in (("clean", -0.26), ("phone_ideal", 0), ("phone_real", 0.26)):
            r = I.loc[(v, c)]
            ax.plot([r.lo, r.hi], [yy + dy] * 2, color=VC[v], lw=1.1, zorder=2)
            ax.plot(r.auc, yy + dy, VM[v], color=VC[v], ms=3.6, mec="white", mew=0.3, zorder=3)
    ax.set_yticks(yt, yl)
    ax.set_ylim(y - 0.6, -1.3)
    ax.tick_params(axis="y", length=0)
    lo, hi = S.lo.min(), S.hi.max()
    ax.set_xlim(min(0.12, lo - 0.02), max(0.88, hi + 0.02))
    for yy, t in heads:
        ax.text(
            -0.01,
            yy,
            t,
            transform=ax.get_yaxis_transform(),
            fontsize=8,
            fontweight="bold",
            color=INK,
            va="center",
            ha="right",
        )
    ax.set_xlabel("Chance that a random AI clip has the higher value (0.5 = the clue says nothing)")
    ax.grid(axis="x", color="#E3E8ED", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.text(0.5 - thr - 0.012, -0.75, "← lower in AI speech", ha="right", va="center", fontsize=8, color=MUTE)
    ax.text(0.5 + thr + 0.012, -0.75, "higher in AI speech →", ha="left", va="center", fontsize=8, color=MUTE)
    fig.legend(
        [Line2D([], [], color=VC[v], marker=VM[v], ms=4, lw=1.1) for v in VC]
        + [Rectangle((0, 0), 1, 1, color="#EEF1F4")],
        [VERSION[v].capitalize() for v in VC] + ["too weak to count as clear"],
        loc="outside lower center",
        ncols=4,
    )
    return fig


# ---------------------------------------------------------------- 6 what survives
def fig_survival(V, lab, off):
    fig, ax = plt.subplots(figsize=(7.2, 4.9), layout="constrained")
    k = V[V.clear].copy()
    s = np.sign(k.auc_clean - 0.5)
    k["x"] = 2 * (k.auc_clean - 0.5) * s
    k["y"] = 2 * (k.auc_phone_real - 0.5) * s
    m = max(k.x.max(), k.y.max()) + 0.06
    ax.plot([0, m], [0, m], color=MUTE, lw=1)
    ax.plot([0, m], [0, m / 2], color=MUTE, lw=1, ls=(0, (4, 3)))
    ax.axhline(0, color="#B8C1CA", lw=0.8)
    mk = dict(frequency=("o", "#4C86B8"), pitch=("s", "#7A4E9C"), timing=("^", "#8A5A1A"))
    for g, (a, c) in mk.items():
        q = k[k.group == g]
        su = q[q.survives_phone_real]
        lo = q[~q.survives_phone_real]
        ax.plot(su.x, su.y, a, color=c, ms=6, mec="white", mew=0.5, label=f"{g.capitalize()} clue")
        ax.plot(lo.x, lo.y, a, mfc="white", mec=c, ms=6, mew=1.2)
    for r in k.itertuples():
        if r.clue in lab:
            dx, dy, ha = off.get(r.clue, (6, 0, "left"))
            ax.annotate(
                NAME[r.clue],
                (r.x, r.y),
                (dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.4,
                color=INK,
                arrowprops=(
                    dict(arrowstyle="-", lw=0.5, color="#9AA5B1", shrinkA=0, shrinkB=3)
                    if max(abs(dx), abs(dy)) > 11
                    else None
                ),
            )
    ax.text(m * 0.985, m * 0.985 + 0.012, "nothing lost", ha="right", va="bottom", fontsize=7.4, color=MUTE)
    ax.text(m * 0.985, m / 2 + 0.012, "half lost", ha="right", va="bottom", fontsize=7.4, color=MUTE)
    ax.set_xlim(min(0.17, k.x.min() - 0.03), m + 0.01)
    ax.set_ylim(min(-0.05, k.y.min() - 0.04), m + 0.03)
    ax.set_xlabel("Separation on clean audio (0 = none, 1 = perfect)")
    ax.set_ylabel("Separation left on rough phone audio")
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", mfc="white", mec=INK, lw=0, ms=6, mew=1.2))
    l.append("open mark: did not survive")
    fig.legend(h, l, loc="outside lower center", ncols=4)
    return fig


# ---------------------------------------------------------------- 7 and 8 heat maps
def _lum(c):
    r = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in mpl.colors.to_rgb(c)]
    return 0.2126 * r[0] + 0.7152 * r[1] + 0.0722 * r[2]


def readable(im, v):
    """White or dark text, whichever has more contrast on the cell colour of value v."""
    b = _lum(im.cmap(im.norm(v))[:3])
    return "white" if 1.05 / (b + 0.05) > (b + 0.05) / (_lum(INK) + 0.05) else INK


def heat(ax, M, rows, cols, cmap, vmin, vmax, fmt, dark, fs=7.2):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(
                j,
                i,
                "n/a" if not np.isfinite(v) else fmt(v),
                ha="center",
                va="center",
                fontsize=fs,
                color=readable(im, v) if np.isfinite(v) else INK,
            )
    return im


def fig_generators(G, clues):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.255 * len(clues) + 1.3), layout="constrained", sharey=True)
    for ax, v, t in zip(axs, ("clean", "phone_real"), ("Clean copy", "Rough phone copy")):
        M = (
            G[G.version == v]
            .pivot(index="clue", columns="generator", values="auc")
            .reindex(index=clues, columns=GEN_ORDER)
            .to_numpy(float)
        )
        im = heat(
            ax,
            M,
            [NAME[c] for c in clues],
            [
                GEN[g].replace(" ", "\n").replace("-", "-\n", 1) if g in ("pocket", "matcha_lj") else GEN[g]
                for g in GEN_ORDER
            ],
            DIV,
            0.05,
            0.95,
            lambda z: f"{z:.2f}".lstrip("0") if z < 1 else "1.0",
            lambda z: z < 0.2 or z > 0.84,
            7,
        )
        ax.set_title(t)
        plt.setp(ax.get_xticklabels(), rotation=90)
    cb = fig.colorbar(
        im,
        ax=axs,
        orientation="horizontal",
        fraction=0.035,
        pad=0.02,
        aspect=45,
        ticks=[0.1, 0.3, 0.5, 0.7, 0.9],
    )
    cb.outline.set_visible(False)
    cb.set_label("blue: lower in AI        0.5: no difference        orange: higher in AI")
    return fig


def fig_damage(K, clues, conds):
    M = (
        K.pivot(index="clue", columns="condition", values="kept")
        .reindex(index=clues, columns=conds)
        .to_numpy(float)
        * 100
    )
    fig, ax = plt.subplots(figsize=(7.2, 0.25 * len(clues) + 1.15), layout="constrained")
    cm = mpl.colors.LinearSegmentedColormap.from_list(
        "k", ["#FFFFFF", "#CFE0EF", "#7FA9CF", "#1F5A92", "#123A60"]
    )
    im = heat(
        ax,
        np.clip(M, -20, 140),
        [NAME[c] for c in clues],
        [
            dict(
                [
                    ("8 kHz only", "8 kHz only"),
                    ("300-3,400 Hz band", "phone band"),
                    ("band + G.711", "ideal phone copy"),
                ]
            ).get(
                c,
                c.replace("+ ", "")
                .replace("noise", "chatter")
                .replace("buffering 8/min", "buffering")
                .replace("GSM mobile codec", "GSM codec")
                .replace("Opus 12 kbit/s", "Opus codec"),
            )
            for c in conds
        ],
        cm,
        0,
        120,
        lambda z: f"{max(0.0, z):.0f}",
        lambda z: z > 58,
        7.2,
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, ticks=[0, 50, 100])
    cb.outline.set_visible(False)
    cb.set_label("% of clean strength left")
    return fig


# ---------------------------------------------------------------- 9 distributions
def fig_distributions(d, clues, n_col=3):
    n = len(clues)
    r = int(np.ceil(n / n_col))
    fig, axs = plt.subplots(r, n_col, figsize=(7.2, 2.35 * r + 0.35), layout="constrained")
    axs = np.atleast_1d(axs).ravel()
    for ax, c in zip(axs, clues):
        for i, v in enumerate(("clean", "phone_ideal", "phone_real")):
            for lab, dx, col, hat in ((0, -0.19, REAL, None), (1, 0.19, AIC, "////")):
                x = d[(d.version == v) & (d.label == lab)][c].dropna().to_numpy(float)
                q = np.percentile(x, [5, 25, 50, 75, 95])
                p = i + dx
                ax.plot([p, p], [q[0], q[1]], color=col, lw=1)
                ax.plot([p, p], [q[3], q[4]], color=col, lw=1)
                ax.add_patch(
                    Rectangle(
                        (p - 0.15, q[1]),
                        0.30,
                        q[3] - q[1],
                        fc=mpl.colors.to_rgba(col, 0.28),
                        ec=col,
                        lw=1,
                        hatch=hat,
                    )
                )
                ax.plot([p - 0.15, p + 0.15], [q[2]] * 2, color=INK, lw=1.8, solid_capstyle="butt")
        ax.set_xticks(range(3), ["clean", "ideal\nphone", "rough\nphone"])
        ax.set_xlim(-0.5, 2.5)
        ax.margins(y=0.06)
        ax.autoscale_view()
        ax.set_title(NAME[c])
        ax.set_ylabel(UNIT[c])
    [a.set_visible(False) for a in axs[n:]]
    fig.legend(
        [
            Rectangle((0, 0), 1, 1, fc=mpl.colors.to_rgba(REAL, 0.28), ec=REAL),
            Rectangle((0, 0), 1, 1, fc=mpl.colors.to_rgba(AIC, 0.28), ec=AIC, hatch="////"),
            Line2D([], [], color=INK, lw=1.8),
            Line2D([], [], color=MUTE, lw=1),
        ],
        ["real people", "AI voices", "median", "5th to 95th percentile"],
        loc="outside lower center",
        ncols=4,
    )
    return fig


# ---------------------------------------------------------------- 11 clip length, 12 overlap, 13 leakage
def fig_length(LN, clues, version="phone_real"):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.25), layout="constrained", sharey=True)
    x = [0, 1, 2]
    LN = LN[LN.version == version]
    CT = [VC["phone_real"], "#4C86B8", "#7A4E9C", "#8A5A1A"]
    for ax, (g, t) in zip(axs, GROUPS):
        for c, st, mk, col in zip(
            [c for c in clues if LN[LN.clue == c].group.iloc[0] == g][:4], ("-", "--", ":", "-."), "osD^", CT
        ):
            q = LN[LN.clue == c].set_index("window").reindex(["4 s", "10 s", "whole"])
            ax.plot(x, q.strength, ls=st, marker=mk, ms=4, color=col, lw=1.4, label=NAME[c])
        ax.set_xticks(x, ["4 s", "10 s", "whole\nclip"])
        ax.set_xlim(-0.2, 2.2)
        ax.set_title(t.replace(" and voice-quality", "").replace(" and breath", ""))
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=7, handlelength=2.8)
    axs[0].set_ylabel("How strongly the clue\nmarks an AI system")
    axs[0].set_ylim(0, None)
    return fig


def fig_overlap(R, clues):
    M = R.loc[clues, clues].to_numpy(float).copy()
    n = len(clues)
    M[np.triu_indices(n, 1)] = np.nan
    fig, ax = plt.subplots(figsize=(7.2, 0.262 * n + 1.5), layout="constrained")
    D2 = mpl.colors.LinearSegmentedColormap.from_list("c", ["#7A4E9C", "#F7F7F7", "#1F5A92"])
    D2.set_bad("white")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=D2, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n), [NAME[c] for c in clues], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), [NAME[c] for c in clues])
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    for i in range(n):
        for j in range(i + 1):
            ax.text(
                j,
                i,
                f"{M[i, j]:.1f}".replace("-0.0", "0.0"),
                ha="center",
                va="center",
                fontsize=7,
                color=readable(im, M[i, j]),
            )
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    cb.set_label("rank correlation")
    return fig


def fig_leakage(L):
    fig, ax = plt.subplots(figsize=(7.2, 0.29 * L.item.nunique() + 1.1), layout="constrained")
    it = list(dict.fromkeys(L.item))
    ax.axvspan(0.4, 0.6, color="#EEF1F4", zorder=0)
    ax.axvline(0.5, color=MUTE, lw=0.9)
    for v, dy in (("clean", -0.17), ("phone_real", 0.17)):
        q = L[L.version == v]
        y = np.array([it.index(i) for i in q["item"]]) + dy
        ax.hlines(y, q.lo, q.hi, color=VC[v], lw=1.1)
        ax.plot(q.auc, y, VM[v], color=VC[v], ms=4.5, mec="white", mew=0.3, label=VERSION[v].capitalize())
    ax.set_yticks(range(len(it)), it)
    ax.set_ylim(len(it) - 0.4, -0.6)
    ax.set_xlim(min(0.15, L.lo.min() - 0.03), max(0.85, L.hi.max() + 0.03))
    ax.set_xlabel("Chance that a random AI clip has the higher value (0.5 = gives nothing away)")
    ax.grid(axis="x", color="#E3E8ED", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.legend(loc="outside lower center", ncols=2)
    return fig


# ---------------------------------------------------------------- 3 phone copies against real calls
def fig_channel(LT, BG):
    """LT: dict name -> (freq, mean dB). BG: dict name -> background levels in dB relative to speech."""
    fig, axs = plt.subplots(
        1, 2, figsize=(7.2, 2.9), layout="constrained", gridspec_kw=dict(width_ratios=[1.45, 1])
    )
    ax = axs[0]
    ST = {
        "clean": ("-", VC["clean"]),
        "phone_ideal": ("--", VC["phone_ideal"]),
        "phone_real": ("-", VC["phone_real"]),
        "real_call": (":", AIC),
    }
    ax.axvspan(0.3, 3.4, color="#EEF1F4", zorder=0)
    ax.text(1.85, 3.2, "telephone band, 300-3,400 Hz", ha="center", fontsize=7, color=MUTE)
    for v, (f, y) in LT.items():
        ls, c = ST[v]
        ax.plot(
            f / 1000, y, ls=ls, color=c, lw=1.6 if v != "real_call" else 2.0, label=VERSION[v].capitalize()
        )
    ax.set_xlim(0, 4)
    ax.set_ylim(-52, 7)
    ax.set_xlabel("frequency (kHz)")
    ax.set_ylabel("average speech level (dB)")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax = axs[1]
    for i, (v, x) in enumerate(BG.items()):
        q = np.nanpercentile(x, [5, 25, 50, 75, 95])
        c = ST[v][1]
        ax.plot([i, i], [q[0], q[1]], color=c, lw=1.1)
        ax.plot([i, i], [q[3], q[4]], color=c, lw=1.1)
        ax.add_patch(
            Rectangle(
                (i - 0.3, q[1]),
                0.6,
                q[3] - q[1],
                fc=mpl.colors.to_rgba(c, 0.28),
                ec=c,
                lw=1.1,
                hatch="////" if v == "real_call" else None,
            )
        )
        ax.plot([i - 0.3, i + 0.3], [q[2]] * 2, color=INK, lw=1.8, solid_capstyle="butt")
    ax.set_xticks(range(len(BG)), ["ideal\nphone copy", "rough\nphone copy", "real\nphone calls"][: len(BG)])
    ax.set_xlim(-0.6, len(BG) - 0.4)
    ax.margins(y=0.08)
    ax.autoscale_view(scalex=False)
    ax.set_ylabel("background in pauses\n(dB, speech = 0)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return fig


# ---------------------------------------------------------------- 4 is the ruler right?
def fig_ruler(W, P, Bt):
    """W: known-answer voices. P: pause finder scores. Bt: breath finder scores."""
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.7), layout="constrained")
    LB = dict(clean="clean", phone_ideal="ideal\nphone", phone_real="rough\nphone")
    for ax, (t, a, b, n, u, lim) in zip(
        axs.ravel(),
        (
            ("pitch", "true_f0", "f0_mean", "Average pitch", "Hz", (60, 345)),
            ("jitter", "true_jitter", "jitter_local", "Jitter", "%", (-0.3, 4.9)),
            ("shimmer", "true_shimmer", "shimmer_local", "Shimmer", "%", (-1, 18.5)),
            ("formant", "true_F1", "f1_mean", "First formant (F1)", "Hz", (230, 900)),
        ),
    ):
        q = W[W.test == t]
        ax.plot(lim, lim, color="#B8C1CA", lw=1, zorder=0)
        for v in ("clean", "phone_ideal"):
            e = q[q.version == v]
            ax.plot(
                e[a],
                e[b],
                VM[v],
                color=VC[v],
                ms=4,
                mec="white",
                mew=0.4,
                alpha=0.9,
                label=VERSION[v].capitalize(),
            )
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(n)
        ax.set_xlabel(f"set by us ({u})")
        ax.set_ylabel(f"measured ({u})")
    vs = ["clean", "phone_ideal", "phone_real"]
    for ax, D, (k1, n1), (k2, n2), t in (
        (axs[1, 1], P, ("recall", "found"), ("precision", "correct"), "Pauses"),
        (axs[1, 2], Bt, ("sensitivity", "found"), ("precision", "correct"), "Breaths"),
    ):
        for i, v in enumerate(vs):
            r = D[D.version == v].iloc[0]
            for k, dx, h in ((k1, -0.19, None), (k2, 0.19, "////")):
                ax.bar(
                    i + dx,
                    100 * r[k],
                    0.34,
                    color=mpl.colors.to_rgba(VC[v], 0.55 if h is None else 0.25),
                    ec=VC[v],
                    hatch=h,
                    lw=0.9,
                )
                ax.text(i + dx, 100 * r[k] + 2, f"{100 * r[k]:.0f}", ha="center", fontsize=7)
        ax.set_xticks(range(3), [LB[v] for v in vs])
        ax.set_ylim(0, 116)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("%")
        ax.set_title(t)
    h, l = axs[0, 0].get_legend_handles_labels()
    h += [
        Line2D([], [], color="#B8C1CA", lw=1),
        Rectangle((0, 0), 1, 1, fc="#C9D3DC", ec=INK),
        Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="////"),
    ]
    l += ["perfect ruler", "share of true ones found", "share of finds that are true"]
    fig.legend(h, l, loc="outside lower center", ncols=5, columnspacing=1.2, handletextpad=0.5)
    return fig


# ---------------------------------------------------------------- 10 the same words, different pauses
def fig_barcode(pairs, tmax=None):
    """pairs: list of (generator, real_id, ai_id). Bars are speech, gaps are pauses, triangles are breaths."""
    import vg_features as vf

    fig, ax = plt.subplots(figsize=(7.2, 0.37 * len(pairs) + 1.0), layout="constrained")
    y = 0
    yt, yl = [], []
    m = 0
    for g, a, b in pairs:
        for c, col, dy, hat in ((a, REAL, 0, None), (b, AIC, 0.42, "////")):
            x, sr = sf.read(f"{B}/audio/clean/{c}.flac")
            o, d = vf.measure(x, sr, full=True)
            dur = len(x) / sr
            cuts = [0] + [z for q in d["d"]["p"] for z in q] + [dur]
            m = max(m, dur)
            for s, e in zip(cuts[::2], cuts[1::2]):
                ax.add_patch(
                    Rectangle(
                        (s, y + dy - 0.17),
                        e - s,
                        0.34,
                        fc=mpl.colors.to_rgba(col, 0.8 if hat is None else 0.45),
                        ec=col,
                        lw=0.5,
                        hatch=hat,
                    )
                )
            for u, v, *_ in d["breaths"]:
                ax.plot((u + v) / 2, y + dy, "v", color=INK, ms=4, mec="white", mew=0.4)
        yt.append(y + 0.21)
        yl.append(GEN[g])
        y += 1.12
    ax.set_xlim(0, tmax or m + 0.2)
    ax.set_ylim(y - 0.42, -0.35)
    ax.set_yticks(yt, yl)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time (s)")
    fig.legend(
        [
            Rectangle((0, 0), 1, 1, fc=mpl.colors.to_rgba(REAL, 0.8)),
            Rectangle((0, 0), 1, 1, fc=mpl.colors.to_rgba(AIC, 0.45), ec=AIC, hatch="////"),
            Line2D([], [], marker="v", color=INK, lw=0, ms=4),
        ],
        ["real person talking", "AI voice, same words", "breath found (gaps are pauses)"],
        loc="outside lower center",
        ncols=3,
    )
    return fig


# ---------------------------------------------------------------- 7 what the phone line erases (all seven systems, direction free)
def fig_fingerprint(FP, n_per=(9, 8, 8)):
    I = FP.set_index(["version", "clue"])
    fig, ax = plt.subplots(figsize=(7.2, 5.5), layout="constrained")
    y = 0
    yt, yl = [], []
    ch = FP.chance_level.iloc[0]
    m = FP.hi.max()
    ax.axvspan(0, ch, color="#EEF1F4", zorder=0)
    for (g, t), n in zip(GROUPS, n_per):
        ax.text(
            -0.01,
            y,
            t,
            transform=ax.get_yaxis_transform(),
            fontsize=8,
            fontweight="bold",
            color=INK,
            va="center",
            ha="right",
        )
        y += 1
        for c in (
            FP[(FP.version == "clean") & (FP.group == g)]
            .sort_values("strength", ascending=False)
            .clue.head(n)
        ):
            a, b, r = (I.loc[(v, c)].strength for v in ("clean", "phone_ideal", "phone_real"))
            k = r / a
            ax.plot([a, r], [y, y], color="#B8C1CA", lw=2.2, zorder=1, solid_capstyle="butt")
            for v, x in (("clean", a), ("phone_ideal", b), ("phone_real", r)):
                ax.plot(
                    x,
                    y,
                    VM[v],
                    color=VC[v],
                    ms=5.5 if v != "phone_ideal" else 4.5,
                    mec="white",
                    mew=0.5,
                    zorder=3,
                )
            ax.text(
                1.0,
                y,
                f"{100 * k:.0f}%",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=7.4,
                color="#9A4C08" if k < 0.5 else INK,
                fontweight="bold" if k < 0.5 else None,
            )
            yt.append(y)
            yl.append(NAME[c])
            y += 1
        y += 0.5
    ax.text(
        1.0, 0, "kept", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, color=INK
    )
    ax.set_yticks(yt, yl)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.6, -0.8)
    ax.set_xlim(0, FP[FP.version == "clean"].strength.max() * 1.22)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E3E8ED", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("How strongly the clue marks an AI system (0 = not at all, 1 = perfectly)", x=0.42)
    fig.legend(
        [Line2D([], [], color=VC[v], marker=VM[v], ms=5, lw=0) for v in VC]
        + [Rectangle((0, 0), 1, 1, color="#EEF1F4")],
        [VERSION[v].capitalize() for v in VC] + ["what pure chance gives"],
        loc="outside lower center",
        ncols=4,
    )
    return fig


# ---------------------------------------------------------------- 9 people against each AI system
def fig_ranges(d, clues):
    """Middle half (box), median and 5th-95th percentile of people and of each AI system, clean (filled) and rough phone copy (hatched)."""
    r = int(np.ceil(len(clues) / 3))
    fig, axs = plt.subplots(r, 3, figsize=(7.2, 1.72 * r + 0.85), layout="constrained", sharex=True)
    gs = ["human"] + GEN_ORDER
    for ax, c in zip(axs.ravel(), clues):
        h = d[(d.version == "clean") & (d.label == 0)][c].dropna()
        ax.axhspan(*np.percentile(h, [25, 75]), color="#E4EDF6", zorder=0)
        hi, lo = -np.inf, np.inf
        for i, g in enumerate(gs):
            col = REAL if g == "human" else AIC
            for v, dx, hat, al in (("clean", -0.2, None, 0.45), ("phone_real", 0.2, "/////", 0.12)):
                x = d[(d.version == v) & (d.generator == g)][c].dropna().to_numpy(float)
                q = np.percentile(x, [5, 25, 50, 75, 95])
                p = i + dx
                hi, lo = max(hi, q[4]), min(lo, q[0])
                ax.plot([p, p], [q[0], q[1]], color=col, lw=0.9)
                ax.plot([p, p], [q[3], q[4]], color=col, lw=0.9)
                ax.add_patch(
                    Rectangle(
                        (p - 0.17, q[1]),
                        0.34,
                        q[3] - q[1],
                        fc=mpl.colors.to_rgba(col, al),
                        ec=col,
                        lw=0.9,
                        hatch=hat,
                        zorder=2,
                    )
                )
                ax.plot([p - 0.17, p + 0.17], [q[2]] * 2, color=INK, lw=1.8, solid_capstyle="butt", zorder=3)
        ax.set_xlim(-0.55, 7.55)
        ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
        ax.set_title(
            f"{NAME[c]} ({UNIT[c].replace('semitones per s', 'st/s').replace('semitones', 'st').replace('Hz per s', 'Hz/s')})"
        )
        ax.set_xticks(
            range(8),
            ["People"] + [GEN[g].replace("-TTS", "").replace("TTS", "").strip() for g in GEN_ORDER],
            rotation=55,
            ha="right",
            rotation_mode="anchor",
        )
    fig.legend(
        [
            Rectangle((0, 0), 1, 1, fc=mpl.colors.to_rgba(MUTE, 0.45), ec=MUTE),
            Rectangle((0, 0), 1, 1, fc=mpl.colors.to_rgba(MUTE, 0.12), ec=MUTE, hatch="/////"),
            Rectangle((0, 0), 1, 1, fc="#E4EDF6"),
            Line2D([], [], color=INK, lw=1.8),
        ],
        ["clean copy", "rough phone copy", "middle half of people (clean)", "median"],
        loc="outside lower center",
        ncols=4,
    )
    return fig
