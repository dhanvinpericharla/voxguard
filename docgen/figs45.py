"""Figures of the report on Steps 4 and 5. Reads finished result files only; nothing is trained or scored here.
usage: python figs45.py test|val figure [figure ...]      figures: planned rounds words systems confidence"""

import sys, os, json, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

B = "/voxguard"
S = f"{B}/step4"
O = f"{B}/figures45"
REAL, AIC, INK, MUTE, UN = "#1F5A92", "#D06A12", "#1F2933", "#6B6B6B", "#C9D1D8"
os.makedirs(O, exist_ok=True)
part = sys.argv[1]
import glob as _g

_k = [f for f in _g.glob("/plugins")]
exec(Path(_k[0]).read_text()) if len(_k) == 1 else None
apply_figure_style(sizes=(10, 9, 8))
os.environ.setdefault("CS_WORKDIR", "/tmp/figcheck")
os.makedirs("/tmp/figcheck", exist_ok=True)
NAME = {
    "frequency": "Frequency",
    "pitch": "Pitch",
    "timing": "Timing",
    "all": "All clues",
    "net": "Spectrogram",
}
SYS = {
    "zipvoice": "ZipVoice",
    "knnvc": "kNN-VC",
    "vits_vctk": "VITS",
    "matcha_lj": "Matcha-TTS",
    "pocket": "Pocket TTS",
    "kokoro": "Kokoro",
    "kitten": "KittenTTS",
}
VER = {"clean": "Good recording", "phone_ideal": "Good phone line", "phone_rough": "Bad phone line"}


def done(fig, name, width):
    p = f"{O}/{name}.png"
    fig.savefig(p)
    check_figure(fig, p, final_width_in=width, min_pt=7)
    plt.close(fig)


def planned():
    # Shows: Ten planned models: dot plots. Left: phone error of five models, known and new AI systems. Right: error of All clues and Spectrogram from clean to bad phone.
    # Methods:
    # 1. Equal error rate per model on recordings of 8 seconds or longer, every AI system with the same weight.
    # 2. Left: average of good and bad phone line, models trained on the mix of clean and phone sound.
    # 3. Right: models trained on clean sound only, all AI systems together.
    # 4. Bars show 95% intervals from drawing the people again 2,000 times.
    H = json.load(open(f"{S}/results_{part}/hypotheses.json"))
    E = pd.read_csv(f"{S}/results_{part}/errors.csv")
    fig, ax = plt.subplots(
        1, 2, figsize=(7.2, 3.3), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1])
    )
    groups = (
        [
            ("known systems", "AI systems it learned from", REAL, "o"),
            ("unheard systems", "New AI systems", AIC, "D"),
        ]
        if part == "test"
        else [("all systems", "AI systems it learned from", REAL, "o")]
    )
    for i, m in enumerate(NAME):
        for j, (g, lab, c, mk) in enumerate(groups):
            q = H[f"{g} | mix"]["phone_error"][m]
            y = i + (j - (len(groups) - 1) / 2) * 0.26
            ax[0].plot([q["low"], q["high"]], [y, y], color=c, lw=1.8, solid_capstyle="butt")
            ax[0].plot(q["value"], y, mk, color=c, ms=6, label=lab if i == 0 else None)
    ax[0].set_yticks(range(5), NAME.values())
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, 71)
    ax[0].axvline(50, color=MUTE, lw=1, ls=(0, (4, 3)))
    ax[0].text(50.8, 4.62, "guessing", color=MUTE, fontsize=8, va="center")
    ax[0].set_xlabel("Error on phone calls (EER, %)")
    ax[0].set_title("Which clues work on the phone?")
    ax[0].set_ylim(4.8, -0.6)
    ax[0].legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.2), ncols=2, handletextpad=0.4, columnspacing=1.2
    )
    for m, c, mk, ls in (("all", REAL, "o", "-"), ("net", AIC, "s", "--")):
        q = (
            E[
                (E.model == m)
                & (E.recipe == "clean")
                & (E["size"] == "8 s or longer")
                & (E.systems == "all systems")
            ]
            .set_index("version")
            .loc[list(VER)]
        )
        x = np.arange(3) + (0.05 if m == "net" else -0.05)
        ax[1].plot(x, q.eer, ls=ls, marker=mk, color=c, lw=1.8, ms=6, label=NAME[m])
        for a, l, h in zip(x, q.low, q.high):
            ax[1].plot([a, a], [l, h], color=c, lw=1.4, alpha=0.75)
    ax[1].set_xticks(range(3), ["Clean", "Good\nphone", "Bad\nphone"])
    ax[1].set_ylim(0, 65)
    ax[1].set_xlim(-0.35, 2.35)
    ax[1].axhline(50, color=MUTE, lw=1, ls=(0, (4, 3)))
    ax[1].set_ylabel("Error (EER, %)")
    ax[1].set_title("Trained on clean sound only")
    ax[1].legend(loc="upper center", ncols=2, columnspacing=1.0, handletextpad=0.5, handlelength=1.6)
    done(fig, "planned", 6.9)


def rounds():
    # Shows: Progress of the software's model: line plot, improvement rounds across, equal error rate up, new and known AI systems.
    # Methods:
    # 1. After every kept improvement the model was trained again without one AI system and its relatives, four times.
    # 2. New: error on the system that was left out. Known: error on the four systems of Steps 1 to 3 when they are in training.
    # 3. Validation people only, recordings of 5 seconds or longer, average of five kinds of recordings.
    R = [r for r in json.load(open(f"{B}/docgen/rounds.json")) if r.get("plot")]
    fig, ax = plt.subplots(figsize=(6.6, 3.2), layout="constrained")
    x = np.arange(len(R))
    for k, lab, c, mk in (("new", "New AI systems", AIC, "D"), ("known", "Known AI systems", REAL, "o")):
        y = [r[k] for r in R]
        ax.plot(x, y, marker=mk, color=c, lw=2, ms=6)
        for a, b in zip(x, y):
            ax.annotate(
                f"{b:.0f}",
                (a, b),
                xytext=(7 if k == "new" else 0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=c,
            )
        ax.annotate(
            lab,
            (x[-1], y[-1]),
            xytext=(9, -5 if k == "new" else 0),
            textcoords="offset points",
            va="center",
            color=c,
            fontsize=10,
        )
    ax.axhline(50, color=MUTE, lw=1, ls=(0, (4, 3)))
    ax.text(len(R) - 1, 51, "guessing", color=MUTE, fontsize=9, ha="center")
    ax.set_xticks(x, [r["plot"] for r in R])
    ax.set_ylim(0, 57)
    ax.set_xlim(-0.4, len(R) + 0.35)
    ax.set_ylabel("Error (EER, %)")
    done(fig, "rounds", 6.2)


def hundred(v):
    """Whole numbers that add up to 100, rounded the same way as on the website."""
    f = [int(x) for x in v]
    order = sorted(range(len(v)), key=lambda i: f[i] - v[i])
    for i in order[: 100 - sum(f)]:
        f[i] += 1
    return f


def words():
    # Shows: Answers of VoxGuard: stacked bars, share of likely real, not sure and likely fake, for real people, known and new AI systems on three kinds of recordings.
    # Methods:
    # 1. The website's own program checked every recording of at least 4 seconds from people it never met.
    # 2. Every AI system has the same weight. Bars show how often each word was given, in percent.
    W = json.load(open(f"{S}/results_app/summary_{part}.json"))["words"]
    G = [("real", "Real people"), ("known", "AI voices, known kinds")] + (
        [("new", "AI voices, new kinds")] if part == "test" else []
    )
    fig, axs = plt.subplots(len(G), 1, figsize=(6.9, 1.25 * len(G) + 0.55), layout="constrained", sharex=True)
    for ax, (g, t) in zip(axs, G):
        for i, (v, n) in enumerate(VER.items()):
            left = 0
            for s, c, tc in zip(
                hundred([W[v][g][w][0] for w in ("real", "unsure", "fake")]),
                (REAL, UN, AIC),
                ("white", INK, "white"),
            ):
                ax.barh(i, s, left=left, color=c, height=0.72, edgecolor="white", lw=0.8)
                if s >= 5:
                    ax.text(
                        left + s / 2,
                        i,
                        f"{s:.0f}",
                        ha="center",
                        va="center",
                        color=tc,
                        fontsize=9,
                        fontweight="bold",
                    )
                left += s
        ax.set_yticks(range(3), VER.values())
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


def systems():
    # Shows: Error of VoxGuard for each AI system: dot plot, equal error rate across, seven systems, three kinds of recordings.
    # Methods:
    # 1. For each AI system, its recordings are compared with all real recordings of the test people, 8 seconds or longer.
    # 2. The equal error rate is the share of wrong answers where both mistakes happen equally often.
    Y = json.load(open(f"{S}/results_app/summary_{part}.json"))["by_system"]
    L = [s for s in SYS if f"clean|{s}" in Y]
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(L) + 1.15), layout="constrained")
    for i, s in enumerate(L):
        v = [Y[f"{q}|{s}"]["eer"] for q in VER]
        ax.plot([min(v), max(v)], [i, i], color="#D5DCE2", lw=3, zorder=1)
        for q, c, mk in zip(v, ("#8A97A3", "#4C86B8", "#0F2F4E"), "osD"):
            ax.plot(q, i, mk, color=c, ms=7, zorder=3)
    ax.set_yticks(range(len(L)), [SYS[s] + ("" if i < 4 else "  (new)") for i, s in enumerate(L)])
    ax.invert_yaxis()
    ax.axvline(50, color=MUTE, lw=1, ls=(0, (4, 3)))
    ax.text(49.2, len(L) - 1, "guessing", color=MUTE, fontsize=8, ha="right", va="center")
    ax.set_xlim(-1.5, 55)
    ax.set_xlabel("Error (EER, %)")
    ax.grid(axis="x", color="#E8ECEF", lw=0.8)
    ax.set_axisbelow(True)
    if len(L) > 4:
        ax.axhline(3.5, color=MUTE, lw=0.8)
    fig.legend(
        [
            plt.Line2D([], [], color=c, marker=m, ls="", ms=7)
            for c, m in zip(("#8A97A3", "#4C86B8", "#0F2F4E"), "osD")
        ],
        VER.values(),
        loc="outside upper center",
        ncols=3,
        handletextpad=0.3,
    )
    done(fig, "systems", 6.2)


def confidence():
    # Shows: Does the confidence score mean what it says? Line plot, chance of AI shown by VoxGuard across, share that really was AI up, known and new AI systems.
    # Methods:
    # 1. Recordings are sorted into groups by the chance of AI that the program showed.
    # 2. In every group the share of recordings that really were AI is counted; real and AI recordings weigh the same, and every AI system weighs the same.
    C = json.load(open(f"{S}/results_app/calibration_{part}.json"))
    fig, ax = plt.subplots(figsize=(4.4, 3.6), layout="constrained")
    ax.plot([0, 100], [0, 100], color=MUTE, lw=1, ls=(0, (4, 3)))
    for k, lab, c, mk in (("known", "Known AI systems", REAL, "o"), ("new", "New AI systems", AIC, "D")):
        if k in C:
            q = C[k]
            ax.plot(
                [r["said"] for r in q], [r["true"] for r in q], marker=mk, color=c, lw=1.8, ms=6, label=lab
            )
    ax.set_xlabel("Chance of AI that VoxGuard shows (%)")
    ax.set_ylabel("Recordings that really were AI (%)")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.legend(loc="upper left")
    done(fig, "confidence", 4.4)


for f in sys.argv[2:]:
    globals()[f]()
