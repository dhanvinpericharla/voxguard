"""Figures of the report on version 3. Reads finished result files only; nothing is trained or scored here.
usage: python figs3.py results3|results3_rehearsal figure [figure ...]      figures: words versions groups clues lengths systems rounds confidence
"""

import sys, os, json, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

B = "/voxguard"
S = f"{B}/{sys.argv[1]}"
O = f"{B}/figures3"
REAL, AIC, INK, MUTE, UN = "#1F5A92", "#D06A12", "#1F2933", "#6B6B6B", "#C9D1D8"
os.makedirs(O, exist_ok=True)
exec(
    open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read()
)  # helpers for the look and the check of figures; run this program inside a Claude Science cell
apply_figure_style(sizes=(10, 9, 8))
os.environ.setdefault("CS_WORKDIR", "/tmp/figcheck")
os.makedirs("/tmp/figcheck", exist_ok=True)
WAY = {
    "clean": "Original file",
    "file": "Compressed file",
    "mic": "Microphone in a room",
    "replay": "Loudspeaker",
    "phone_good": "Good phone line",
    "phone_bad": "Bad phone line",
}
KN, UK = "known services, new recordings", "unknown AI models"
GRP = {
    "frequency": "Frequency",
    "pitch": "Pitch",
    "timing": "Timing",
    "breath": "Breath",
    "background": "Background",
    "all clues": "All clues together",
    "ear": "Trained ear alone",
    "both": "VoxGuard (both judges)",
}


def done(fig, name, width):
    p = f"{O}/{name}.png"
    fig.savefig(p)
    check_figure(fig, p, final_width_in=width, min_pt=7)
    plt.close(fig)


def hundred(v):
    """Whole numbers that add up to 100, rounded the same way as on the website."""
    f = [int(x) for x in v]
    order = sorted(range(len(v)), key=lambda i: f[i] - v[i])
    for i in order[: 100 - sum(f)]:
        f[i] += 1
    return f


def bars(ax, i, v, height=0.74):
    left = 0
    for s, c, tc in zip(hundred(v), (REAL, UN, AIC), ("white", INK, "white")):
        ax.barh(i, s, left=left, color=c, height=height, edgecolor="white", lw=0.8)
        if s >= 5:
            ax.text(
                left + s / 2, i, f"{s:.0f}", ha="center", va="center", color=tc, fontsize=9, fontweight="bold"
            )
        left += s


def words():
    # Shows: Answers of VoxGuard in the sealed test: stacked bars, share of likely real, not sure and likely fake, for real people, known AI services and a new collection of 48 open AI models in six ways.
    # Methods:
    # 1. The frozen judges checked every test recording once in each way; recordings with less than 2 seconds of talking are refused and not counted.
    # 2. Every AI system and every collection of real people has the same weight. Bars show how often each word was given, in percent.
    A = pd.read_csv(f"{S}/answers.csv")
    A = A[A.version == "version 3"]
    G = [
        ("real people", "Real people"),
        (KN, "AI voices of known services, new recordings"),
        (UK, "AI voices from a new collection of 48 open models"),
    ]
    G = [g for g in G if (A.who == g[0]).any()]
    W = [w for w in WAY if (A.sound == w).any()]
    fig, axs = plt.subplots(len(G), 1, figsize=(6.9, 1.95 * len(G) + 0.45), layout="constrained", sharex=True)
    for ax, (g, t) in zip(axs, G):
        for i, w in enumerate(W):
            r = A[(A.who == g) & (A.sound == w)]
            bars(ax, i, r.iloc[0][["real", "unsure", "fake"]].astype(float).tolist()) if len(r) else None
        ax.set_yticks(range(len(W)), [WAY[w] for w in W])
        ax.invert_yaxis()
        ax.set_title(t, loc="left")
        ax.set_xlim(0, 100)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
        if ax is not axs[-1]:
            ax.tick_params(labelbottom=False)
    axs[-1].set_xlabel("Out of 100 recordings")
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in (REAL, UN, AIC)],
        ["“likely real”", "“not sure”", "“likely fake”"],
        loc="outside upper center",
        ncols=3,
    )
    done(fig, "words", 6.9)


def versions():
    # Shows: Version 2 against version 3 on the same recordings: stacked bars, share of likely real, not sure and likely fake for AI voices and for real people on three kinds of sound.
    # Methods:
    # 1. Both versions heard the same recordings; only those that version 2 accepts for its rule of 4 seconds of talking get an answer from it, the others count as refused (white gap).
    # 2. Every AI system and every collection of real people has the same weight.
    V = pd.read_csv(f"{S}/versions.csv")
    K = ["clean", "phone_good", "phone_bad"]
    fig, axs = plt.subplots(2, 1, figsize=(6.9, 4.5), layout="constrained", sharex=True)
    for ax, (g, t) in zip(axs, (("AI voices", "AI voices"), ("real people", "Real people"))):
        lab = []
        for i, k in enumerate(K):
            for j, v in enumerate(("version 2", "version 3")):
                r = V[(V.sound == k) & (V.who == g) & (V.version == v)].iloc[0]
                y = i * 2.45 + j
                left = 0
                lab.append((y, f"{WAY[k]}, {v[-1:]}"))
                for s, c, tc in zip((r.real, r.unsure, r.fake), (REAL, UN, AIC), ("white", INK, "white")):
                    ax.barh(y, s, left=left, color=c, height=0.86, edgecolor="white", lw=0.8)
                    if s >= 5:
                        ax.text(
                            left + s / 2,
                            y,
                            f"{s:.0f}",
                            ha="center",
                            va="center",
                            color=tc,
                            fontsize=9,
                            fontweight="bold",
                        )
                    left += s
                if left < 96:
                    ax.text(left + 1.2, y, "refused", va="center", color=MUTE, fontsize=8)
        ax.set_yticks([y for y, _ in lab], [f"version {l[-1]}" for _, l in lab])
        ax.invert_yaxis()
        ax.set_title(t, loc="left")
        ax.set_xlim(0, 100)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
        for i, k in enumerate(K):
            ax.text(
                -0.135,
                i * 2.45 + 0.5,
                WAY[k].replace(" phone", "\nphone").replace(" file", "\nfile"),
                ha="right",
                va="center",
                fontsize=9,
                transform=ax.get_yaxis_transform(),
            )
    axs[-1].set_xlabel("Out of 100 recordings")
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in (REAL, UN, AIC)],
        ["“likely real”", "“not sure”", "“likely fake”"],
        loc="outside upper center",
        ncols=3,
    )
    done(fig, "versions", 6.9)


def groups():
    # Shows: Error on phone sound for every clue group, all clues, the trained ear and VoxGuard: dot plot, equal error rate across, known AI services and a new collection of 48 open models.
    # Methods:
    # 1. Every group of clues and all clues together get the same kind of small classifier and the same training recordings.
    # 2. Dots show the average of the good and the bad phone line, bars the 95% interval from drawing people and AI voices again 2,000 times.
    H = json.load(open(f"{S}/hypotheses.json"))
    fig, ax = plt.subplots(figsize=(6.9, 3.7), layout="constrained")
    for j, (w, lab, c, mk) in enumerate(
        ((KN, "Known AI services", REAL, "o"), (UK, "New collection, 48 open models", AIC, "D"))
    ):
        for i, g in enumerate(GRP):
            q = H[w]["phone_error"][g]
            y = i + (j - 0.5) * 0.28
            ax.plot([q["low"], q["high"]], [y, y], color=c, lw=1.8, solid_capstyle="butt")
            ax.plot(q["value"], y, mk, color=c, ms=6, label=lab if i == 0 else None)
    ax.set_yticks(range(len(GRP)), GRP.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.axvline(50, color=MUTE, lw=1, ls=(0, (4, 3)))
    ax.text(50.8, 6.5, "guessing", color=MUTE, fontsize=8, va="center")
    ax.axhline(4.5, color="#D5DCE2", lw=0.9)
    ax.set_xlabel("Error on phone sound (EER, %)")
    ax.grid(axis="x", color="#E8ECEF", lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(loc="outside upper center", ncols=2, handletextpad=0.4)
    done(fig, "groups", 6.9)


def clues():
    # Shows: The single clues that still work best through the phone line: dot plot, equal error rate across, twelve clues, clean sound, good and bad phone line.
    # Methods:
    # 1. Every clue alone separates real and AI recordings of the sealed test; its direction (more means AI, or less) comes from the training recordings.
    # 2. Clean sound is measured at the same 8,000 numbers a second as phone sound. The twelve clues with the lowest average phone error are shown.
    sys.path.insert(0, f"{B}/docgen")
    from clue_words import WORDS

    C = pd.read_csv(f"{S}/clues_and_phone.csv").head(12)
    fig, ax = plt.subplots(figsize=(6.9, 4.3), layout="constrained")
    for i, r in enumerate(C.itertuples()):
        v = [r.clean8k, r.phone_good, r.phone_bad]
        ax.plot([min(v), max(v)], [i, i], color="#D5DCE2", lw=3, zorder=1)
        for q, c, mk in zip(v, ("#8A97A3", "#4C86B8", "#0F2F4E"), "osD"):
            ax.plot(q, i, mk, color=c, ms=7, zorder=3)
    ax.set_yticks(range(len(C)), [f"{WORDS.get(r.clue, r.clue)} ({r.group})" for r in C.itertuples()])
    ax.invert_yaxis()
    lo = min(C[["clean8k", "phone_good", "phone_bad"]].min())
    ax.set_xlim(max(0, lo - 4), 52)
    ax.axvline(50, color=MUTE, lw=1, ls=(0, (4, 3)))
    ax.set_xlabel("Error of this clue alone (EER, %), dashed line: guessing")
    ax.grid(axis="x", color="#E8ECEF", lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(
        [
            plt.Line2D([], [], color=c, marker=m, ls="", ms=7)
            for c, m in zip(("#8A97A3", "#4C86B8", "#0F2F4E"), "osD")
        ],
        ["Clean sound", "Good phone line", "Bad phone line"],
        loc="outside upper center",
        ncols=3,
        handletextpad=0.3,
    )
    done(fig, "clues", 6.9)


def lengths():
    # Shows: Error of VoxGuard for 4, 10 and 30 seconds of the same calls: line plot, length across, equal error rate up, clean sound, good and bad phone line.
    # Methods:
    # 1. The same calls of 30 seconds are checked after 4, 10 and 30 seconds, cut as the website cuts, with the frozen judges.
    # 2. Bars show 95% intervals from drawing people and AI voices again 2,000 times.
    L = pd.read_csv(f"{S}/lengths.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.3), layout="constrained")
    X = ["4 seconds", "10 seconds", "30 seconds"]
    for j, (k, c, mk) in enumerate(
        (("clean", "#8A97A3", "o"), ("phone_good", "#4C86B8", "s"), ("phone_bad", "#0F2F4E", "D"))
    ):
        q = L[L.sound == k].set_index("length").loc[X]
        x = np.arange(3) + (j - 1) * 0.07
        ax.plot(
            x,
            q.value,
            marker=mk,
            color=c,
            lw=1.8,
            ms=6,
            label={"clean": "Original file", "phone_good": "Good phone line", "phone_bad": "Bad phone line"}[
                k
            ],
        )
        for a, l, h in zip(x, q.low, q.high):
            ax.plot([a, a], [l, h], color=c, lw=1.3)
    ax.set_xticks(range(3), X)
    ax.set_ylim(0, None)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylabel("Error (EER, %)")
    fig.legend(loc="outside upper center", ncols=3, handletextpad=0.4, columnspacing=1.2)
    done(fig, "lengths", 5.2)


def systems():
    # Shows: Answers for every collection of AI voices in the test: stacked bars of likely real, not sure and likely fake, original files on the left and phone lines on the right.
    # Methods:
    # 1. One row per collection; "New collection (48 open models)" is the collection openspeech, in which every recording counts the same here.
    # 2. Phone lines: good and bad line together.
    C = pd.read_csv(f"{S}/by_collection.csv")
    C = C[C.label == 1]
    order = C[C.sound == "clean"].sort_values("fake", ascending=False).collection.tolist()
    NAME = json.load(open(f"{B}/docgen/collection_names.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(order) + 1.0), layout="constrained", sharey=True)
    for ax, (t, K) in zip(axs, (("Original file", ["clean"]), ("Phone lines", ["phone_good", "phone_bad"]))):
        for i, c in enumerate(order):
            q = C[(C.collection == c) & C.sound.isin(K)]
            n = q.recordings.values
            n.sum() and bars(
                ax, i, [float((q[k] * n).sum() / n.sum()) for k in ("real", "unsure", "fake")], 0.78
            )
        ax.set_title(t, loc="left")
        ax.set_xlim(0, 100)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("Out of 100 recordings")
    axs[0].set_yticks(range(len(order)), [NAME.get(c, c) for c in order])
    axs[0].invert_yaxis()
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in (REAL, UN, AIC)],
        ["“likely real”", "“not sure”", "“likely fake”"],
        loc="outside upper center",
        ncols=3,
    )
    done(fig, "systems", 7.2)


def confidence():
    # Shows: Does the confidence score mean what it says? Line plot, chance of AI shown by VoxGuard across, share that really was AI up, known AI services and a new collection of 48 open models.
    # Methods:
    # 1. The sounds of the test are sorted into groups by the chance of AI that the program showed.
    # 2. In every group the share of sounds that really were AI is counted; real and AI weigh the same, and every AI system weighs the same.
    C = pd.read_csv(f"{S}/confidence.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.6), layout="constrained")
    ax.plot([0, 100], [0, 100], color=MUTE, lw=1, ls=(0, (4, 3)))
    for k, lab, c, mk in (
        ("known services", "Known AI services", REAL, "o"),
        ("unknown AI models", "New collection, 48 open models", AIC, "D"),
    ):
        q = C[C.ai == k]
        ax.plot(q.said, q.true, marker=mk, color=c, lw=1.8, ms=6, label=lab)
    ax.set_xlabel("Chance of AI that VoxGuard shows (%)")
    ax.set_ylabel("Recordings that really were AI (%)")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.legend(loc="upper left")
    done(fig, "confidence", 4.4)


for f in sys.argv[2:]:
    globals()[f]()
