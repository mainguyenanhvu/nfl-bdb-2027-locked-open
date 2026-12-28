"""Figures 1 to 4. usage: display.py <Big Data Bowl 2027 parquet folder> <pair table parquet>; needs every out/ file; writes figures/"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, pyarrow.parquet as pq
from matplotlib.colors import to_rgba
from PIL import Image
import engine as E, forecast as F

FIG = E.H / "figures"; INK, MUTE, GRID, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#a3a3a3"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 12, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 13, "axes.titleweight": "bold", "figure.dpi": 130, "savefig.dpi": 130})
load = lambda n: json.loads((E.O / n).read_text()); FC, CP, US, SH = (load(n) for n in ("forecast.json", "couple.json", "use.json", "shown.json"))


def turn(x, y, ref):
    """field coordinates -> offence moving up the page, seen from the receiver's projected spot"""
    s = 1 if SH["dir"] == "right" else -1; return -s * (np.asarray(y, float) - ref[1]), s * (np.asarray(x, float) - ref[0])


def rep():
    A = pd.read_parquet(E.O / "forecast.parquet"); z = A[(A.h == .5) & (A.game_id == SH["game_id"]) & (A.play_id == SH["play_id"]) & (A.wr == SH["wr"]) & (A.cb == SH["cb"])].iloc[0]; SH["dir"] = z.play_direction
    t = pq.read_table(E.D / "game_tracking_2025.parquet", columns=["nfl_id", "time", "x", "y", "event"], filters=[("game_id", "=", SH["game_id"]), ("play_id", "=", SH["play_id"]), ("nfl_id", "in", [SH["wr"], SH["cb"]])]).to_pandas(); t["time"] = pd.to_datetime(t.time)
    snap, thr = t[t.event == "ball_snap"].time.min(), t[t.event == "pass_forward"].time.min(); t = t[t.time.between(snap, thr)].drop_duplicates(["nfl_id", "time"]); t["b"] = (thr - t.time).dt.total_seconds().round(1); rng = np.random.default_rng(1); C = F.drill_clouds()[.5]
    ref = (z.wrpx, z.wrpy); P = {r: turn(*(lambda q: (q.x, q.y))(t[t.nfl_id == SH[r]].sort_values("time")), ref) for r in ("wr", "cb")}; b = t[t.nfl_id == SH["wr"]].sort_values("time").b.to_numpy(); cl = {r: turn(*F.place(r, z, *F.draw(C[r], z[r + "s"], rng)), ref) for r in ("wr", "cb")}
    pr = {r: turn(z[r + "px"], z[r + "py"], ref) for r in ("wr", "cb")}; col = dict(wr=BLUE, cb=ORANGE); who = dict(wr=SH["wname"], cb=SH["cname"])
    al = np.concatenate([np.r_[P[r][0], cl[r][0]] for r in P]); up = np.concatenate([np.r_[P[r][1], cl[r][1]] for r in P]); lim = (min(al.min() - 1.2, -5), max(al.max() + 1.2, 5)), (up.min() - 1, up.max() + 1.6)

    def paint(ax, k, cloud, end=False):
        ax.set(xlim=lim[0], ylim=lim[1], aspect="equal", xticks=[], yticks=[]); [ax.spines[s].set_visible(False) for s in ax.spines]
        for v in range(-30, 30):
            if lim[1][0] < v < lim[1][1]: ax.axhline(v, color=GRID, lw=.8 if v % 5 else 1.8, zorder=0)
        for r in ("cb", "wr"):
            if cloud: ax.scatter(*cl[r], s=5, color=col[r], alpha=.16, lw=0, zorder=1)
            ax.plot(P[r][0][:k + 1], P[r][1][:k + 1], color=col[r], lw=2.4, zorder=3); ax.plot(P[r][0][k], P[r][1][k], "o", ms=12, color=col[r], mec="white", mew=2, zorder=5)
            if cloud and not end: ax.annotate("", pr[r], (P[r][0][k], P[r][1][k]), arrowprops=dict(arrowstyle="-|>", color=col[r], lw=2, shrinkA=6, shrinkB=0), zorder=4)
        ax.plot([P["wr"][0][k], P["cb"][0][k]], [P["wr"][1][k], P["cb"][1][k]], color=INK, lw=1.2, ls=(0, (3, 2)), zorder=2)
        for r, o in (("wr", "cb"), ("cb", "wr")):
            left = P[r][0][k] < P[o][0][k]; ax.annotate(who[r], (P[r][0][k], P[r][1][k]), xytext=(-12 if left else 12, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=12, fontweight="bold", zorder=6, bbox=dict(fc="white", ec="none", alpha=.75, pad=1))
    k5, n = int(np.flatnonzero(b == .5)[0]), len(b) - 1; gap = lambda k: float(np.hypot(P["wr"][0][k] - P["cb"][0][k], P["wr"][1][k] - P["cb"][1][k])); pc = f"{100 * SH['p_combine']:.0f}%"
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.9)); w = ax
    for a, (k, c, e, ti) in zip(w, ((k5, False, False, f"1. Half a second before the throw\n{gap(k5):.1f} yd apart: looks covered"), (k5, True, False, f"2. Same moment, where each can be\n{pc} of draws are open"), (n, True, True, f"3. At the throw\n{gap(n):.1f} yd apart: open"))): paint(a, k, c, e); a.set_title(ti, fontsize=13)
    fig.text(.01, .015, "Arrow: spot at the throw if the player keeps his velocity.  Cloud: Combine drill movement around that spot.  Grid: 1 yd.", fontsize=11, color=MUTE); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(FIG / "rep.png"); plt.close(fig); im = []

    def frame(k, cloud, end, text):
        f, a = plt.subplots(figsize=(6.2, 7)); paint(a, k, cloud, end); a.set_title(text, fontsize=15); f.tight_layout(); f.canvas.draw(); im.append(Image.fromarray(np.asarray(f.canvas.buffer_rgba())[..., :3]).quantize(96)); plt.close(f)
    dur = []
    for k in range(n + 1):
        if k == k5:
            frame(k, False, False, f"0.5 s before the throw: {gap(k):.1f} yd apart\nLooks covered"); dur.append(1500); frame(k, True, False, f"Where each can be at the throw\n{pc} of draws are open: LOCKED OPEN"); dur.append(2600)
        else: frame(k, k > k5, k > k5, f"{b[k]:.1f} s before the throw\n{gap(k):.1f} yd apart" if k < n else f"The throw: {gap(k):.1f} yd apart\nThe ball went to another receiver"); dur.append(130 if k < n else 3000)
    im[0].save(FIG / "rep.gif", save_all=True, append_images=im[1:], duration=dur, loop=0); print("rep", gap(k5), gap(n), len(im))


def lock():
    A = pd.read_parquet(E.O / "forecast.parquet"); z = A[A.h == .5]; fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1.15, 1])); a = ax[0]
    for m, c, l in (((z.p_combine > .1) & (z.p_combine < .9), GRAY, "live"), (z.p_combine <= .1, ORANGE, "locked covered"), (z.p_combine >= .9, BLUE, "locked open")): q = z[m]; a.scatter(q.proj, q.sep, s=22, color=to_rgba(c, .6), edgecolor="white", lw=.4, label=f"{l} ({len(q)})")
    a.axhline(2, color=INK, lw=1); a.set(xlim=(0, 10), ylim=(0, 10), xlabel="Projected gap, 0.5 s before the throw (yd)", ylabel="Real gap at the throw (yd)", title=f"All {len(z):,} reps: no locked call was wrong"); a.text(9.9, 2.12, "open: 2 yd or more", ha="right", fontsize=11, color=INK); a.legend(frameon=False, loc="upper left", fontsize=11, title="Call", alignment="left"); a.grid(color=GRID, lw=.7); a.set_axisbelow(True)
    b = ax[1]; M = US["margin"]; hs = [h for h in M if M[h]["covered"] is not None]; y = [float(h) for h in hs]; o, c = [M[h]["open"] for h in hs], [M[h]["covered"] for h in hs]
    b.fill_betweenx(y, o, 4, color=BLUE, alpha=.16, lw=0); b.fill_betweenx(y, 0, c, color=ORANGE, alpha=.2, lw=0); b.plot(o, y, "-o", color=BLUE, lw=2, ms=6); b.plot(c, y, "-o", color=ORANGE, lw=2, ms=6)
    for h, i, j in zip(y, o, c): b.text(i + .08, h, f"{i:.1f}", va="center", fontsize=11); b.text(j - .08, h, f"{j:.1f}", va="center", ha="right", fontsize=11)
    b.text(3.4, .22, "LOCKED\nOPEN", ha="center", fontsize=13, fontweight="bold"); b.text(.55, .22, "LOCKED\nCOVERED", ha="center", fontsize=13, fontweight="bold"); b.text(1.9, .56, "live", ha="center", fontsize=13, color=MUTE)
    b.set(xlim=(0, 4), ylim=(.08, .62), xlabel="Projected gap (yd)", ylabel="Seconds before the throw", title="The margin a receiver needs"); fig.tight_layout(); fig.savefig(FIG / "lock.png"); plt.close(fig)


def clock():
    H = CP["by_h"]; hs = sorted(H, key=float); x = [float(h) for h in hs]; fig, a = plt.subplots(figsize=(10, 4.8))
    for k, c, l, dy in (("p_yards", GRAY, "Yards between them, fitted on NFL reps", 0), ("p_combine", ORANGE, "Combine clouds, each player alone", 0), ("p", BLUE, "Combine clouds + copying", 0)): a.plot(x, [H[h]["logloss"][k] for h in hs], "-o", color=c, lw=2.2, ms=7, label=l)
    a.axvspan(.25, .7, color="#f1f1f1", zorder=0); a.text(.475, 1.27, "drills run alone\nare enough", ha="center", va="top", fontsize=12, color=MUTE); a.set(xlim=(2.05, .25), ylim=(0, 1.3), xlabel="Seconds before the throw", ylabel="Forecast error (log loss, lower is better)"); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); a.legend(frameon=False, loc="lower left", fontsize=11.5)
    a.annotate("off the scale:\n1.36 at 1.5 s", (1.62, 1.27), fontsize=11, color=INK, ha="center", va="top"); fig.tight_layout(); fig.savefig(FIG / "clock.png"); plt.close(fig)


def copy():
    H = CP["by_h"]; hs = ["0.5", "1.0", "1.5", "2.0"]; fig, ax = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw=dict(width_ratios=[1, 1.15])); a = ax[0]; x = np.arange(4)
    for d, c, v, l in ((-.19, ORANGE, [H[h]["copied"] for h in hs], "the receiver he covers"), (.19, GRAY, [H[h]["placebo_copied"] for h in hs], "another receiver on the same route")):
        m = np.array([q[0] for q in v]); lo, hi = (np.array([(q[1][0] if len(q) == 2 else q[1]) for q in v]), np.array([(q[1][1] if len(q) == 2 else q[2]) for q in v]))
        a.bar(x + d, m, .34, color=c, label=l); a.errorbar(x + d, m, [m - lo, hi - m], fmt="none", ecolor=INK, lw=1.3)
        for i, q in zip(x + d, zip(m, hi)): a.text(i, q[1] + .015, f"{100 * q[0]:.0f}%", ha="center", fontsize=11)
    a.set(xticks=x, xticklabels=[f"{h} s" for h in hs], ylim=(0, 1.08), xlabel="Window before the throw", title="Share of the movement a corner copies", yticks=[0, .25, .5, .75, 1], yticklabels=["0", "25%", "50%", "75%", "100%"]); a.legend(frameon=False, loc="upper left", fontsize=11, ncol=1); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
    B = pd.read_csv(E.O / "corners.csv").sort_values("m"); b = ax[1]; y = np.arange(len(B)); b.axvline(CP["corners"]["mean"], color=INK, lw=1, ls=(0, (3, 2))); b.hlines(y, B.m - 1.96 * B.se, B.m + 1.96 * B.se, color=ORANGE, lw=2, alpha=.55); b.plot(B.m, y, "o", color=ORANGE, ms=8, mec="white")
    b.set(yticks=y, yticklabels=[f"{n}  ({k})" for n, k in zip(B.name, B.n)], xlim=(.1, 1.1), xticks=[.25, .5, .75, 1], xticklabels=["25%", "50%", "75%", "100%"], xlabel="Share copied in the last second (reps in brackets)", title=f"{len(B)} corners with 25 reps or more"); b.tick_params(axis="y", labelsize=11, colors=INK, length=0); b.grid(axis="x", color=GRID, lw=.7); b.set_axisbelow(True); fig.tight_layout(); fig.savefig(FIG / "copy.png"); plt.close(fig)


rep(); lock(); clock(); copy()
