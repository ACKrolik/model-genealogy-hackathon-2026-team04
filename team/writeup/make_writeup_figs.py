"""Figures for WRITEUP.md (ORION). Every number below is hardcoded from STATUS.md, MIRA's forecast ledger, ISOLATION_PREREG.md
and writeup-raw.md; no node data is needed. Re-run after updating the numbers:  python make_writeup_figs.py  -> figs/*.png
Palette: validated default categorical slots 1-2 (blue #2a78d6, orange #eb6834), gray for baselines, light surface."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches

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
off = ["#1\nfamily prior\n12:03", "#2\n+ recipe copy\n12:35", "#3\n+ control {}\n13:05", "#4\n+ sibling lift\n13:35", "#5\nisolation v1\n14:46", "#6\n#4 + pooled\npresence 15:17", "#7\nlearned judge\n(hybrid) 15:47", "#8\ntrace-incl. own-\noutput judge 16:17", "#9\n.85·#7 + .15·iso v3\n(deviation) ~16:50", "#10\n.70·#7 + .30·iso v3\n(grid) ~17:25", "#11\n.50·#7 + .50·iso v3\n(grid) ~17:55", "#12\nisolation v3\n(award entry) ~18:00", "#13\nfamily-weighted\nblend ~18:10"]
priv = [69.92, 71.25, 72.19, 72.91, 70.77, 69.25, 75.13, 63.19, 76.11, 76.93, 77.60, 75.69, 76.01]
pub = [81.50, 81.50, 81.50, 88.11, 77.08, 88.11, 73.73, 69.00, 75.76, 77.76, 80.02, 82.00, 75.83]
fig, ax = plt.subplots(figsize=(17.8, 4.4))
x = range(len(off)); w = 0.36
b1 = ax.bar([i - w / 2 - 0.01 for i in x], priv, w, color=BLUE, label="private (34 hidden students, scored)")
b2 = ax.bar([i + w / 2 + 0.01 for i in x], pub, w, color=ORANGE, label="public (9 students; in-sample for #1-#4, #6)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.4, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_xticks(list(x)); ax.set_xticklabels(off, fontsize=8.5)
ax.set_ylim(50, 92); ax.set_ylabel("score (50 = all-zero, 100 = perfect)")
ax.set_title("Official submissions: one change each (best private 77.60, #11)")
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
ax.text(4, 84.5, "isolation v1:\nno reference model", ha="center", fontsize=8, color=INK2); ax.text(11, 85.5, "isolation award entry:\none fixed unrelated reference", ha="center", fontsize=8, color=INK2)
save(fig, "a_official_ladder.png")

# (b) public-vs-private gap per official
gap = [p - q for p, q in zip(pub, priv)]
fig, ax = plt.subplots(figsize=(17.8, 3.8))
bars = ax.bar(range(len(off)), gap, 0.55, color=BLUE)
for r, g in zip(bars, gap):
    ax.text(r.get_x() + r.get_width() / 2, (g + 0.25) if g >= 0 else (g - 1.3), f"{g:+.1f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(off))); ax.set_xticklabels(off, fontsize=8.5)
ax.set_ylabel("public − private (points)"); ax.set_ylim(-3, 22)
ax.set_title("Public vs private gap per official (in-sample fits overstate by 9-19 points)")
ax.text(4, 10.2, "#5 public:\nmixed", ha="center", fontsize=8, color=INK2)
ax.text(6, 3.0, "#7 public:\nnot held-out", ha="center", fontsize=8, color=INK2)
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
ax.text(66.9, 0.5, "global-prior track (official #5; before the 14:46 fix)", ha="right", va="center", fontsize=7.5, color=INK2)
save(fig, "c_isolation_ladder.png")

# (d) bugs found and fixed (timeline + effect)
bugs = [("12:10", "reasoning-format bug: teacher reasoning dropped", "lift AUC 0.47 → 0.67 (raw) / 0.69 (z)"),
        ("13:19", "cohort transpose bug (gpt-oss square expert matrices)", "'twin' cos 1.000 was an artefact (0.984 / 0.968); twin rule fires on 0 students"),
        ("13:41", "LPO render bug (uncovered publics submitted as {})", "prior held-out 57.09 → 67.07; earlier LPO biased low (it had predicted #4 would lose)"),
        ("14:46", "zero-imputation of missing isolation features", "tstat's +7.76 → void; students lacking a feature now get exactly the prior"),
        ("15:04", "generation parser: no thought marker → all text filed as reasoning", "Gemma-12B smoke test showed 100% 'trace', 100% empty answers; fixed"),
        ("15:16", "Gemma-12B never emits the native thought channel (0/160)", "inline rescoring: null result (61.81 → 62.04), not adopted"),
        ("15:42", "Harmony parser: gpt-oss tool calls read as empty answers", "173 answers of 5ea7dcfd recovered (tool action → answer)")]
fig, ax = plt.subplots(figsize=(8.8, 5.2))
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
top1 = [60.6, 28.2, 25.4]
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

# (h) forecast vs outcome per official (change vs the best entry at the time; #5 forecast was absolute, converted vs 72.91)
rows = [("#2 recipe copy", 0.1, None, None, 1.33), ("#3 control {}", 1.5, 1.2, 1.8, 0.94),
        ("#4 sibling lift", -1.0, -3.0, 1.0, 0.71), ("#5 isolation v1", 67.0 - 72.91, 63.0 - 72.91, 71.0 - 72.91, 70.77 - 72.91),
        ("#6 pooled presence", 0.3, -2.0, 2.0, -3.66), ("#7 learned judge*", 1.8, -1.0, 4.5, 2.22), ("#8 own-output judge", 69.5 - 75.13, 64.0 - 75.13, 73.5 - 75.13, 63.19 - 75.13), ("#9 ENS .85 (deviation)", 0.3, -1.0, 1.6, 0.98), ("#10 ENS .70 (grid)", 0.2, None, None, 0.82), ("#11 ENS .50 (grid)", None, None, None, 0.67), ("#12 isolation v3", 73.5 - 77.60, None, None, 75.69 - 77.60)]
fig, ax = plt.subplots(figsize=(7.8, 4.8))
for i, (lab, med, lo, hi, out) in enumerate(rows[::-1]):
    if lo is not None:
        ax.plot([lo, hi], [i, i], color=BLUE, lw=6, alpha=0.35, solid_capstyle="round")
    if med is not None: ax.plot([med], [i], marker="o", ms=8, color=BLUE)
    ax.plot([out], [i], marker="D", ms=8, color=ORANGE)
    ax.text(out, i + 0.28, f"{out:+.2f}", ha="center", fontsize=8.5, color=INK)
ax.axvline(0, color=GRAY, lw=1)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
ax.set_xlabel("private score change vs the best entry at the time (points)")
ax.set_xlim(-13, 5)
ax.set_title("Last pre-submit forecast vs outcome")
ax.plot([], [], marker="o", color=BLUE, ls="", label="forecast (median)"); ax.plot([], [], color=BLUE, lw=6, alpha=0.35, label="80% interval / range")
ax.plot([], [], marker="D", color=ORANGE, ls="", label="outcome")
ax.legend(frameon=False, fontsize=8, loc="upper left")
save(fig, "h_forecast_vs_outcome.png")


# (i) learned-judge pipeline (Felix's template): known recipes -> synthetic students -> own answers -> frozen judge -> held-out transfer
steps = ["known teacher\nrecipes", "24 synthetic students\n(LoRA on Gemma-4-12B)", "one student's\nOWN outputs", "frozen judge\n(8 teacher probs)", "held-out transfer\n(synthetic → real dev)"]
fig, ax = plt.subplots(figsize=(10.4, 2.5)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.2, 2)
for i, t in enumerate(steps):
    x = 0.1 + i * 2.0
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, 0.55), 1.7, 0.9, boxstyle="round,pad=0.04", fc="#eaf2fc" if i != 3 else "#fde9e0", ec=BLUE if i != 3 else ORANGE, lw=1.2))
    ax.text(x + 0.85, 1.0, t, ha="center", va="center", fontsize=8.5, color=INK)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 2.0, 1.0), xytext=(x + 1.72, 1.0), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
ax.text(0.1, 0.02, "AI-assisted visual. The own-output judge reads only the student's own text incl. reasoning traces (isolation-eligible, Henry 15:27).\nThe #7 hybrid instead adds likelihood features + a sibling profile (regular track).", fontsize=8, color=INK2)
ax.set_title("Learned judge: learn the mapping where we know the answer, then transfer")
save(fig, "i_judge_pipeline.png")

# (j) identifiability curve from data/identifiability.csv (s3; char TF-IDF + linear SVM, 8-way, prompt-disjoint, 3 replicates)
import csv, collections, math
rows = list(csv.DictReader(open(pathlib.Path(__file__).with_name("data") / "identifiability.csv")))
acc = collections.defaultdict(list)
for r in rows:
    acc[(r["category"], r["text_field"], int(r["train_prompts_per_teacher"]))].append(float(r["accuracy"]))
cats = [("reasoning", BLUE), ("math", ORANGE), ("IF", "#1baf7a"), ("agentic", "#eda100")]
fig, ax = plt.subplots(figsize=(7.6, 4.0))
for c, col in cats:
    for field, ls, mk in (("full", "-", "o"), ("response", "--", "s")):
        xs = sorted({k[2] for k in acc if k[0] == c and k[1] == field})
        ys = [100 * sum(acc[(c, field, x)]) / len(acc[(c, field, x)]) for x in xs]
        ax.plot(xs, ys, ls=ls, color=col, lw=2, marker=mk, ms=4, label=f"{c} ({'reasoning+response' if field == 'full' else 'response only'})")
ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 32, 64, 96]); ax.set_xticklabels(["2", "4", "8", "16", "32", "64", "96"])
ax.axhline(80, color=GRAY, lw=1, ls=":"); ax.text(2.1, 81.5, "80%", fontsize=8, color=INK2)
ax.axhline(12.5, color=GRAY, lw=1, ls="--"); ax.text(2.1, 14, "chance 12.5%", fontsize=8, color=INK2)
ax.set_ylim(0, 100); ax.set_xlabel("training answers per teacher (prompt-disjoint held-out test)"); ax.set_ylabel("8-way teacher accuracy (%)")
ax.set_title("How much teacher text identifies the teacher")
ax.legend(frameon=False, fontsize=7.2, ncol=2, loc="lower right")
save(fig, "j_identifiability_curve.png")

# (k) descriptive blend curve: private score vs weight w on #7 in w·#7 + (1-w)·iso v3. NOT a selection step.
# Fill BLEND with (w, private, official label) as results land; None = pending.
BLEND = [(1.00, 75.13, "#7"), (0.85, 76.11, "#9"), (0.70, 76.93, "#10"), (0.50, 77.60, "#11"), (0.00, 75.69, "#12 iso v3")]
FAMILY = (76.01, "family-weighted")  # (private, "#13 family") when known; shown as a separate marker, not on the w axis
fig, ax = plt.subplots(figsize=(6.4, 3.4))
pts = [(w, s, l) for w, s, l in BLEND if s is not None]
ax.plot([p[0] for p in pts], [p[1] for p in pts], color=BLUE, lw=2, marker="o", ms=8, zorder=3)
for w, s, l in pts:
    below = l.startswith("#12")
    ax.text(w, s - 0.18 if below else s + 0.18, f"{l}\n{s:.2f}", ha="center", va="top" if below else "bottom", fontsize=8.5, color=INK)
for w, s, l in BLEND:
    if s is None:
        ax.text(w, min(p[1] for p in pts) - 0.2, f"{l}\npending", ha="center", va="top", fontsize=8, color=INK2)
        ax.axvline(w, color=GRAY, lw=0.8, ls=":")
if FAMILY:
    ax.axhline(FAMILY[0], color=ORANGE, lw=1.2, ls="--"); ax.text(0.62, FAMILY[0] - 0.12, f"{FAMILY[1]} blend (#13): {FAMILY[0]:.2f}", ha="left", va="top", fontsize=8, color=INK2)
ax.set_xlim(1.05, -0.05); ax.set_ylim(min(p[1] for p in pts) - 1.4, max(p[1] for p in pts) + 1.0)
ax.set_xlabel("weight on the learned judge #7 (rest: isolation v3)"); ax.set_ylabel("private score")
ax.set_title("Blend curve (descriptive): w·#7 + (1−w)·iso v3")
save(fig, "k_blend_curve.png")
