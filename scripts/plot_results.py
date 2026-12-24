"""Draw results.svg, learning_curves.svg and outcomes.svg in docs/figures from results/runs. Published scores are as their authors reported."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
INK, MUTE, GRID, OURS, OTHER, SECOND = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#a5a49c", "#eb6834"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11, "svg.hashsalt": "yolo-act", "svg.fonttype": "path",
                     "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": INK, "axes.edgecolor": GRID})


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return 100 * (c - h), 100 * (c + h)


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(f"docs/figures/{name}.svg", facecolor="white", bbox_inches="tight", pad_inches=0.2, metadata={"Date": None})
    if name != "learning_curves":  # PNG copies for the Hugging Face model pages
        fig.savefig(f"docs/figures/{name}.png", facecolor="white", bbox_inches="tight", pad_inches=0.2, dpi=130, metadata={"Software": None})


def successes(run):
    return json.load(open(f"results/runs/{run}/benchmark_500.json"))["successes"]


bars = [("ACT, LeRobot (ResNet18)", 415, 500, OTHER), ("YOLO26n policy (this repo)", successes("yolo26n-100k"), 500, OURS),
        ("ACT, original code (ResNet18)", 340, 500, OTHER), ("LeRobot's ACT with YOLO26n (this repo)", successes("lerobot-act-yolo26n-80k"), 500, OURS),
        ("GR00T N1.5 fine-tune (community)", 65, 100, OTHER)]
fig, ax = plt.subplots(figsize=(8.6, 3.1))
for i, (name, k, n, c) in enumerate(bars):
    lo, hi = wilson(k, n)
    ax.barh(i, 100 * k / n, height=0.55, color=c)
    ax.plot([lo, hi], [i, i], color=INK, lw=1.3)
    ax.text(hi + 1.5, i, f"{100 * k / n:.0f}%", va="center", weight="bold")
ax.set_yticks(range(len(bars)), [b[0] for b in bars]); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
ax.xaxis.grid(True, color=GRID, lw=0.8); clean(ax)
ax.set_xlabel("Successful handovers. Blue: trained here. Grey: as reported by others. Black line: 95% interval.", fontsize=10)
save(fig, "results")

fig, ax = plt.subplots(figsize=(8.6, 3.2))
for run, name, c, dy in (("yolo26n-100k", "YOLO26n policy", OURS, 5), ("lerobot-act-yolo26n-80k", "LeRobot's ACT with YOLO26n", SECOND, 9)):
    pts = sorted((int(s), round(e["success_rate"] * e["episodes"]), e["episodes"]) for s, e in json.load(open(f"results/runs/{run}/results.json"))["eval_curve"].items())
    x, y = [p[0] / 1000 for p in pts], [100 * k / n for _, k, n in pts]
    ci = [wilson(k, n) for _, k, n in pts]
    ax.vlines(x, [a for a, _ in ci], [b for _, b in ci], color=c, lw=1.2, alpha=0.6)
    ax.plot(x, y, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name)
ax.set_xlim(0, 105); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
ax.yaxis.grid(True, color=GRID, lw=0.8); clean(ax)
ax.set_xlabel("Training steps (thousands). 50 test episodes per point; lines show 95% intervals."); ax.set_ylabel("Success")
ax.legend(frameon=False, loc="lower right")
save(fig, "learning_curves")


def outcomes(run):
    eps = json.load(open(f"results/runs/{run}/benchmark_500.json"))["per_episode"]
    ok, lifted = sum(e["success"] for e in eps), sum(not e["success"] and e["max_reward"] >= 2 for e in eps)
    return ok, lifted, len(eps) - ok - lifted


# LeRobot's counts come from eval_info.json in their model repo (seeds 1000 to 1499)
rows = [("ACT, LeRobot (ResNet18)", (415, 36, 49)), ("YOLO26n policy (this repo)", outcomes("yolo26n-100k")),
        ("LeRobot's ACT with YOLO26n (this repo)", outcomes("lerobot-act-yolo26n-80k"))]
parts = (("Handover completed", OURS, "white"), ("Lifted, but no handover", SECOND, INK), ("Never lifted the cube", "#c9c8c0", INK))
fig, ax = plt.subplots(figsize=(8.6, 2.5))
for i, (name, counts) in enumerate(rows):
    left = 0
    for n, (label, color, ink) in zip(counts, parts):
        ax.barh(i, n, left=left, height=0.55, color=color, edgecolor="white", linewidth=2, label=label if i == 0 else None)
        ax.text(left + n / 2, i, str(n), ha="center", va="center", color=ink, weight="bold")
        left += n
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
ax.set_xlim(0, 500); ax.set_xticks(range(0, 501, 100)); clean(ax)
ax.set_xlabel("Test episodes, same 500 starting positions", fontsize=10)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.35, 1.0), handlelength=1, fontsize=10)
save(fig, "outcomes")
