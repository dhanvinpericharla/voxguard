"""Figures of the report on version 4. Reads finished result files only; nothing is trained or scored here.
usage: python figs4.py results4|results4_rehearsal figure [figure ...]      figures: words versions groups services confidence
"""

import sys, os, json, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = "/voxguard"
S = f"{B}/{sys.argv[1]}"
O = f"{B}/figures4"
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
    "phone_good": "Good phone line",
    "phone_bad": "Bad phone line",
    "replay": "Loudspeaker",
    "noisy": "Loud place",
}
GRP = {
    "frequency": "Frequency",
    "pitch": "Pitch",
    "timing": "Timing",
    "breath": "Breath",
    "background": "Background",
    "all clues": "All clues together",
    "trained ear alone": "Trained ear alone",
    "version 4": "VoxGuard (both judges)",
}
WHO = [
    ("real people", "Real people"),
    ("known services", "Ready-made AI voices, known services"),
    ("new services and programs", "Ready-made AI voices, new websites and programs"),
    ("copies", "AI copies of real people"),
]
NICE = {
    "copy_varyvoda": "A blogger's own copy (ElevenLabs v4)",
    "copies_thales": "Copies made by students in Toulouse",
    "miotts_06b": "MioTTS 0.6B",
    "firered3": "FireRed 3",
    "dots_tts": "Dots TTS",
    "audio8": "Audio8",
    "audio8_fast": "Audio8 Fast",
    "audio8_realistic": "Audio8 Realistic",
    "step_editx": "Step EditX",
    "sopro": "Sopro",
    "sopro_streaming": "Sopro, streaming",
    "stepaudio3_tts": "StepAudio 3",
    "assemblyai_tts1": "AssemblyAI TTS 1",
    "soniox_tts2": "Soniox TTS 2",
    "gradium_tts": "Gradium",
    "vui_luna": "Vui Luna",
    "giggy_tts": "Giggy",
    "mars5": "MARS5",
    "async_flash15": "Async Flash 1.5",
    "palabra_tts": "Palabra",
    "boson_higgs31": "Boson Higgs 3.1",
    "voicefinder_voyager1": "Voicefinder Voyager 1",
    "voxtral3_tts": "Voxtral 3",
    "smallest_lightning31pro": "Smallest Lightning 3.1 Pro",
    "bland_speech3": "Bland Speech 3",
}


def done(fig, name, width):
    p = f"{O}/{name}.png"
    fig.savefig(p)
    check_figure(fig, p, final_width_in=width, min_pt=7)
    plt.close(fig)


def hundred(v):
    """Whole numbers that add up to 100, rounded the same way as on the website."""
    f = [int(x) for x in v]
    for i in sorted(range(len(v)), key=lambda i: f[i] - v[i])[: 100 - sum(f)]:
        f[i] += 1
    return f


def bars(ax, y, v, height=0.76):
    left = 0
    for s, c, tc in zip(hundred(v), (REAL, UN, AIC), ("white", INK, "white")):
        ax.barh(y, s, left=left, color=c, height=height, edgecolor="white", lw=0.8)
        if s >= 5:
            ax.text(
                left + s / 2, y, f"{s:.0f}", ha="center", va="center", color=tc, fontsize=9, fontweight="bold"
            )
        left += s


def legend(fig):
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in (REAL, UN, AIC)],
        ["“likely real”", "“not sure”", "“likely fake”"],
        loc="outside upper center",
        ncols=3,
    )


def tidy(ax, title):
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_xlim(0, 100)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)


def words():
    # Shows: Answers of version 4 in the sealed test: stacked bars, share of likely real, not sure and likely fake, for real people, known services, new websites and programs, and copies of real people in five ways.
    # Methods:
    # 1. The frozen judges checked every test recording once in each of five ways; recordings with less than 2 seconds of talking are refused and not counted.
    # 2. Every AI collection, website and program and every real person has the same weight inside its group. Bars show how often each word was given, in percent.
    A = pd.read_csv(f"{S}/answers.csv")
    A = A[A.version == "version 4"]
    G = [g for g in WHO if (A.who == g[0]).any()]
    fig, axs = plt.subplots(len(G), 1, figsize=(6.9, 1.72 * len(G) + 0.5), layout="constrained", sharex=True)
    for ax, (g, t) in zip(axs, G):
        for i, w in enumerate(WAY):
            bars(
                ax,
                i,
                A[(A.who == g) & (A.sound == w)].iloc[0][["real", "unsure", "fake"]].astype(float).tolist(),
            )
        ax.set_yticks(range(len(WAY)), WAY.values())
        tidy(ax, t)
        if ax is not axs[-1]:
            ax.tick_params(labelbottom=False)
    axs[-1].set_xlabel("Out of 100 recordings")
    legend(fig)
    done(fig, "words", 6.9)


def versions():
    # Shows: Version 3 against version 4 on the same recordings: stacked bars, share of likely real, not sure and likely fake for AI copies of real people and for real people in five ways.
    # Methods:
    # 1. Both versions heard exactly the same sounds of the sealed test.
    # 2. Every website, program and AI collection and every real person has the same weight inside its group.
    A = pd.read_csv(f"{S}/answers.csv")
    fig, axs = plt.subplots(2, 1, figsize=(6.9, 6.6), layout="constrained", sharex=True)
    for ax, (g, t) in zip(axs, (WHO[3], WHO[0])):
        y, lab = 0, []
        for w in WAY:
            for v in (3, 4):
                bars(
                    ax,
                    y,
                    A[(A.who == g) & (A.sound == w) & (A.version == f"version {v}")]
                    .iloc[0][["real", "unsure", "fake"]]
                    .astype(float)
                    .tolist(),
                    0.86,
                )
                lab.append((y, f"{WAY[w]}, version {v}"))
                y += 1
            y += 0.45
        ax.set_yticks([q for q, _ in lab], [l for _, l in lab])
        tidy(ax, t)
    axs[-1].set_xlabel("Out of 100 recordings")
    legend(fig)
    done(fig, "versions", 6.9)


def groups():
    # Shows: Error on phone sound for every clue group, all clues, the trained ear and VoxGuard: dot plot, equal error rate across, all AI voices of the sealed test.
    # Methods:
    # 1. Every group of clues and all clues together get the same kind of small classifier and the same practice recordings.
    # 2. Dots show the average of the good and the bad phone line, bars the 95% interval from drawing people and AI voices again 2,000 times.
    H = json.load(open(f"{S}/hypotheses.json"))["H1"]["phone_error"]
    fig, ax = plt.subplots(figsize=(6.9, 3.5), layout="constrained")
    for i, g in enumerate(GRP):
        q = H[g]
        c = AIC if g == "all clues" else INK if i > 5 else REAL
        ax.plot([q["low"], q["high"]], [i, i], color=c, lw=2, solid_capstyle="butt")
        ax.plot(q["value"], i, {5: "D", 6: "s", 7: "s"}.get(i, "o"), color=c, ms=7)
    ax.set_yticks(range(len(GRP)), GRP.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.axvline(50, color=MUTE, lw=1, ls=(0, (4, 3)))
    ax.text(50.8, 6.6, "guessing", color=MUTE, fontsize=8, va="center")
    ax.axhline(4.5, color="#D5DCE2", lw=0.9)
    ax.axhline(5.5, color="#D5DCE2", lw=0.9)
    ax.set_xlabel("Error on phone sound (EER, %)")
    ax.grid(axis="x", color="#E8ECEF", lw=0.8)
    ax.set_axisbelow(True)
    done(fig, "groups", 6.9)


def services():
    # Shows: Copies of real people, one row for every website, program or collection: dot plot, share of sounds called likely fake across, version 3 and version 4.
    # Methods:
    # 1. Each row holds all sounds of one website, open program or collection of copies in the sealed test, in all five ways together.
    # 2. Dots show how many of 100 sounds got the answer likely fake. The rows are sorted by the result of version 4.
    Q = pd.read_csv(f"{S}/by_service.csv")
    Q = Q[Q.part == "copies"].sort_values("v4_caught")
    fig, ax = plt.subplots(figsize=(6.9, 0.235 * len(Q) + 1.0), layout="constrained")
    name = lambda u: NICE.get(u.split("|")[-1], u.split("|")[-1].replace("_", " "))
    for i, r in enumerate(Q.itertuples()):
        ax.plot([r.v3_caught, r.v4_caught], [i, i], color="#D5DCE2", lw=2.5, zorder=1)
        ax.plot(r.v3_caught, i, "o", color="#8A97A3", ms=6, zorder=2, label="version 3" if i == 0 else None)
        ax.plot(r.v4_caught, i, "D", color=AIC, ms=6, zorder=3, label="version 4" if i == 0 else None)
    ax.set_yticks(range(len(Q)), [name(u) for u in Q.unit])
    ax.set_ylim(-0.7, len(Q) - 0.3)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("Copies called “likely fake”, out of 100")
    ax.grid(axis="x", color="#E8ECEF", lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(loc="outside upper center", ncols=2, handletextpad=0.4)
    done(fig, "services", 6.9)


def confidence():
    # Shows: Does the chance of AI mean what it says: scatter plot, chance shown by VoxGuard across, share of recordings that really were AI up, versions 3 and 4 in the sealed test.
    # Methods:
    # 1. All sounds of the sealed test were sorted into ten steps of the chance that VoxGuard shows.
    # 2. Every dot compares the average chance in a step with the share of AI among its sounds; real people and AI voices weigh the same. On the dashed line both are equal.
    K = pd.read_csv(f"{S}/confidence.csv")
    fig, ax = plt.subplots(figsize=(4.6, 4.3), layout="constrained")
    ax.plot([0, 100], [0, 100], color=MUTE, lw=1, ls=(0, (4, 3)))
    for v, c, m in ((3, "#8A97A3", "o"), (4, AIC, "D")):
        q = K[K.version == v]
        ax.plot(q.said, q.true, marker=m, color=c, lw=1.6, ms=6, label=f"version {v}")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_xlabel("Chance of AI that VoxGuard shows (%)")
    ax.set_ylabel("Really AI (%)")
    ax.grid(color="#E8ECEF", lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(loc="outside upper center", ncols=2)
    done(fig, "confidence", 4.6)


for f in sys.argv[2:]:
    globals()[f]()
