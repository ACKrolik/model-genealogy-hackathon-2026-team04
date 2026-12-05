"""Figures for WRITEUP.md (ORION). Every number below is hardcoded from STATUS.md, MIRA's forecast ledger, ISOLATION_PREREG.md
and writeup-raw.md; no node data is needed. Re-run after updating the numbers:  python make_writeup_figs.py  -> figs/*.png
Palette: validated default categorical slots 1-2 (blue #2a78d6, orange #eb6834), gray for baselines, light surface."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).with_name("figs"); OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, INK2, SURF = "#2a78d6", "#eb6834", "#9a9890", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 10,
                     "axes.edgecolor": "#d6d5d0", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe7",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 12,
                     "axes.titlelocation": "left", "axes.titlecolor": INK})

def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=160); plt.close(fig); print("wrote", OUT / name)

# (a) official score ladder: private + public per official
off = ["#1\nfamily prior\n12:03", "#2\n+ recipe copy\n12:35", "#3\n+ control {}\n13:05", "#4\n+ sibling lift\n13:35", "#5\nisolation v1\n14:46", "#6\n#4 + pooled\npresence 15:17"]
priv = [69.92, 71.25, 72.19, 72.91, 70.77, 69.25]
pub = [81.50, 81.50, 81.50, 88.11, 77.08, 88.11]
fig, ax = plt.subplots(figsize=(9.4, 4.4))
x = range(len(off)); w = 0.36
b1 = ax.bar([i - w / 2 - 0.01 for i in x], priv, w, color=BLUE, label="private (34 hidden students, scored)")
b2 = ax.bar([i + w / 2 + 0.01 for i in x], pub, w, color=ORANGE, label="public (9 students; in-sample except #5)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.4, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_xticks(list(x)); ax.set_xticklabels(off, fontsize=8.5)
ax.set_ylim(50, 92); ax.set_ylabel("score (50 = all-zero, 100 = perfect)")
ax.set_title("Official submissions: one pre-declared change each (best private 72.91)")
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
ax.text(4, 84.5, "award entry:\nno reference model", ha="center", fontsize=8, color=INK2)
save(fig, "a_official_ladder.png")

# (b) public-vs-private gap per official
gap = [p - q for p, q in zip(pub, priv)]
fig, ax = plt.subplots(figsize=(8.4, 3.5))
bars = ax.bar(range(len(off)), gap, 0.55, color=BLUE)
for r, g in zip(bars, gap):
    ax.text(r.get_x() + r.get_width() / 2, g + 0.25, f"+{g:.1f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(off))); ax.set_xticklabels(off, fontsize=8.5)
ax.set_ylabel("public − private (points)"); ax.set_ylim(0, 22)
ax.set_title("Public fits flatter: in-sample public overstates private by 9-19 points")
ax.text(4, 10.2, "#5 public is\nnot in-sample", ha="center", fontsize=8, color=INK2)
save(fig, "b_public_private_gap.png")

# (c) isolation ladder (dev LOO, 7 public students)
fig, ax = plt.subplots(figsize=(7.6, 3.6))
rows = [("flat prior (no labels per teacher)", 56.45, GRAY), ("+ own likelihood (raw-z)", 59.64, BLUE),
        ("+ fixed Qwen reference (bpb gap)", 60.20, BLUE), ("global public prior (plug-in)", 63.13, GRAY),
        ("+ own likelihood = official #5", 64.62, ORANGE)]
y = list(range(len(rows)))[::-1]
for yi, (lab, v, c) in zip(y, rows):
    ax.barh(yi, v - 50, 0.55, left=50, color=c)
    ax.text(v + 0.15, yi, f"{v:.2f}", va="center", fontsize=9, color=INK)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
ax.set_xlim(50, 67); ax.set_xlabel("held-out score (dev leave-out, 7 public students, twins held out together)")
ax.set_title("In-isolation ladder (student checkpoint alone)")
ax.axhline(1.5, color="#bdbcb6", lw=1)
ax.text(66.9, 3.0, "flat-prior track\n(post-fix, 14:47)", ha="right", fontsize=8, color=INK2)
ax.text(66.9, 1.0, "global-prior track (official #5;\ncomputed before the 14:46 fix)", ha="right", fontsize=8, color=INK2)
save(fig, "c_isolation_ladder.png")

# (d) bugs found and fixed (timeline + effect)
bugs = [("12:10", "reasoning-format bug: teacher reasoning dropped", "lift AUC 0.47 → 0.67 (raw) / 0.69 (z)"),
        ("13:19", "cohort transpose bug (gpt-oss square expert matrices)", "'twin' cos 1.000 was an artefact (0.984 / 0.968); twin rule fires on 0 students"),
        ("13:41", "LPO render bug (uncovered publics submitted as {})", "prior held-out 57.09 → 67.07; earlier LPO biased low (it had predicted #4 would lose)"),
        ("14:46", "zero-imputation of missing isolation features", "tstat's +7.76 → void; students lacking a feature now get exactly the prior")]
fig, ax = plt.subplots(figsize=(8.6, 3.3))
ax.set_xlim(0, 10); ax.set_ylim(-0.6, len(bugs) - 0.4); ax.axis("off")
for i, (t, what, eff) in enumerate(bugs[::-1]):
    ax.plot([0.25], [i], marker="o", ms=8, color=ORANGE)
    ax.text(0.55, i + 0.13, f"{t}  {what}", fontsize=9.5, color=INK, va="center", weight="bold")
    ax.text(0.55, i - 0.22, eff, fontsize=9, color=INK2, va="center")
ax.plot([0.25, 0.25], [0, len(bugs) - 1], color="#d6d5d0", lw=2, zorder=0)
ax.set_title("Bugs found and fixed during the day (each logged as a deviation)")
save(fig, "d_bugs_timeline.png")

# (e) lift AUC per capability vs the teacher-frequency prior
caps = ["reasoning", "math", "agentic", "IF"]; auc = [0.84, 0.68, 0.64, 0.59]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
bars = ax.bar(caps, auc, 0.5, color=BLUE, label="likelihood lift with native-format reasoning")
for r, v in zip(bars, auc):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9, color=INK)
ax.axhline(0.71, color=ORANGE, lw=2, label="teacher-frequency prior (all cells) 0.71")
ax.axhline(0.5, color=GRAY, lw=1, ls="--", label="chance 0.50")
ax.set_ylim(0.4, 0.92); ax.set_ylabel("public AUC (6 students)")
ax.set_title("Teacher signal by capability: strong only for reasoning")
ax.legend(frameon=False, fontsize=8, loc="upper right")
save(fig, "e_lift_auc_by_capability.png")

# (f) synthetic-student benchmark: 24 LoRA students on Gemma-4-12B with KNOWN teachers (top-1 accuracy)
meth = ["sibling contrast\n(base-free, NOT isolation)", "zlib-normalised\nown likelihood (isolation)", "raw own likelihood\n(isolation)"]
top1 = [60.6, 28.0, 25.0]
cols = [GRAY, BLUE, BLUE]
fig, ax = plt.subplots(figsize=(7.2, 3.5))
bars = ax.bar(meth, top1, 0.5, color=cols)
for r, v in zip(bars, top1):
    ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9.5, color=INK)
ax.axhline(12.5, color=GRAY, lw=1, ls="--"); ax.text(0.5, 14.0, "chance 12.5%", fontsize=8, color=INK2, ha="center")
ax.set_ylim(0, 72); ax.set_ylabel("true teacher ranked first (%)")
ax.set_title("Controlled test: 24 synthetic students with known teachers")
ax.tick_params(axis="x", labelsize=8.5)
save(fig, "f_synthetic_benchmark.png")

# (g) teacher identifiability from text alone (prompt-disjoint, char TF-IDF + linear SVM, 8-way, 96 answers/teacher)
caps = ["reasoning", "math", "IF", "agentic"]
withr = [95.6, 88.5, 89.3, 90.4]; respo = [49.3, 76.0, 39.9, 54.4]
fig, ax = plt.subplots(figsize=(7.4, 3.6)); xs = range(len(caps)); w = 0.36
b1 = ax.bar([i - w / 2 - 0.01 for i in xs], withr, w, color=BLUE, label="reasoning + response")
b2 = ax.bar([i + w / 2 + 0.01 for i in xs], respo, w, color=ORANGE, label="response only")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1, f"{r.get_height():.0f}%", ha="center", fontsize=8.5, color=INK)
ax.axhline(12.5, color=GRAY, lw=1, ls="--"); ax.text(0.5, 14, "chance 12.5%", fontsize=8, color=INK2, ha="center")
ax.set_xticks(list(xs)); ax.set_xticklabels(caps); ax.set_ylim(0, 110); ax.set_ylabel("8-way teacher accuracy (%)")
ax.set_title("The teacher's reasoning text is a strong fingerprint")
ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
save(fig, "g_teacher_identifiability.png")
