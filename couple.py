"""How much of the receiver's departure from constant velocity the corner copies, and the Combine forecast repaired with it.
usage: couple.py <Big Data Bowl 2027 parquet folder> <pair table parquet>; needs out/forecast.parquet; writes out/couple.json, out/corners.csv"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import engine as E, forecast as F

A = pd.read_parquet(E.O / "forecast.parquet"); rng = np.random.default_rng(0); R = {"by_h": {}}


def parts(z):
    xy = lambda a: z[[a + "x", a + "y"]].to_numpy(float); return xy("wre") - xy("wrp"), xy("cbe") - xy("cbp"), xy("wrp") - xy("cbp")


def moments(w, c, o): return np.column_stack([(w * w).sum(1), (w * o).sum(1), (o * o).sum(1), (w * c).sum(1), (o * c).sum(1)])


def solve(S): return np.linalg.solve(np.array([[S[0], S[1]], [S[1], S[2]]]), S[3:5])


def fit(z):
    w, c, o = parts(z); m, g = solve(moments(w, c, o).sum(0)); r = c - m * w - g * o; return m, g, float(np.sqrt((r ** 2).sum() / (c ** 2).sum()))


C = F.drill_clouds()
for h in (.3, .5, .7, 1.0, 1.5, 2.0):
    z = A[A.h == h].reset_index(drop=True); w, c, o = parts(z); M = moments(w, c, o); o_ = dict(n=len(z))
    for j, nm in ((0, "copied"), (1, "closed")): o_[nm] = E.jack(z, E.UNITS, lambda k: solve(M[k].sum(0))[j])
    m, g, _ = fit(z); o_["r2"] = float(1 - ((c - m * w - g * o) ** 2).sum() / (c ** 2).sum())
    side = (z.wry.gt(26.65).astype(str) + z.play_direction.astype(str) + z.route_ran.astype(str)).to_numpy(); ix = [np.flatnonzero(side == s) for s in np.unique(side)]; pl = []
    for _ in range(200):
        i = np.arange(len(z))
        for q in ix: i[q] = rng.permutation(q)
        pl.append(solve(moments(w[i], c, o).sum(0))[0])
    o_["placebo_copied"] = [float(np.mean(pl))] + np.percentile(pl, [2.5, 97.5]).tolist()
    f = pd.factorize(z.game_id)[0] % 5; y = (z.sep >= F.OPEN).to_numpy(int); fits = [fit(z[f != k]) for k in range(5)]; S = np.empty((len(z), F.ND), np.float32)
    memo = {s: {r: C[h][r][C[h][r].yr <= s].reset_index(drop=True) for r in ("wr", "cb")} for s in (2023, 2024, 2025)}
    for n, x in enumerate(z.itertuples()):
        m, g, k = fits[f[n]]; a, b = (F.place(r, x, *F.draw(memo[x.season][r], getattr(x, r + "s"), rng)) for r in ("wr", "cb")); ox, oy = x.wrpx - x.cbpx, x.wrpy - x.cbpy
        S[n] = np.hypot(a[0] - x.cbpx - m * (a[0] - x.wrpx) - g * ox - k * (b[0] - x.cbpx), a[1] - x.cbpy - m * (a[1] - x.wrpy) - g * oy - k * (b[1] - x.cbpy))
    z["p"] = F.chance(S); L = {q: F.ll(z[q].to_numpy(), y) for q in ("p", "p_combine", "p_yards", "p_proj")}; d = ((z.p >= .9) | (z.p <= .1)).to_numpy()
    o_.update(fit=dict(zip("mgk", fit(z))), logloss={q: float(v.mean()) for q, v in L.items()}, diff={q: E.jack(z, E.UNITS, lambda k: (L["p"] - L[q])[k].mean()) for q in ("p_combine", "p_yards", "p_proj")},
              decided=dict(share=float(d.mean()), n=int(d.sum()), right=float(((z.p >= .5) == y)[d].mean())),
              coverage={str(q): float(((z.sep >= np.quantile(S, (1 - q) / 2, axis=1)) & (z.sep <= np.quantile(S, (1 + q) / 2, axis=1))).mean()) for q in (.5, .8, .95)})
    R["by_h"][str(h)] = o_; print(h, o_, flush=True)
z = A[A.h == 1.0].reset_index(drop=True); w, c, o = parts(z); m, g = solve(moments(w, c, o).sum(0)); c0 = c - g * o; a, b = (w * c0).sum(1), (w * w).sum(1)
slope = lambda k: a[k].sum() / b[k].sum(); e = pd.read_parquet(E.O / "engines.parquet"); cr = pd.read_parquet(E.D / "combine_results.parquet").drop_duplicates("nfl_id").set_index("nfl_id"); Q = []
for i, q in z.groupby("cb"):
    k = q.index.to_numpy(); gm = z.game_id[k]
    if gm.nunique() < 3: continue
    J = np.array([slope(k[(gm != u).to_numpy()]) for u in gm.unique()]); odd = (q.week % 2 == 1).to_numpy()
    Q.append(dict(cb=i, name=q.cname.iloc[0], n=len(k), games=int(gm.nunique()), m=slope(k), se=float(np.sqrt((len(J) - 1) / len(J) * ((J - J.mean()) ** 2).sum())), odd=slope(k[odd]) if odd.any() else np.nan, even=slope(k[~odd]) if (~odd).any() else np.nan))
B = pd.DataFrame(Q).set_index("cb"); B = B[B.n >= 25].copy(); wt = 1 / B.se ** 2; mu = (wt * B.m).sum() / wt.sum(); qh = (wt * (B.m - mu) ** 2).sum(); t2 = max(0., (qh - len(B) + 1) / (wt.sum() - (wt ** 2).sum() / wt.sum()))
B["shrunk"] = mu + t2 / (t2 + B.se ** 2) * (B.m - mu); B["ssd"] = np.sqrt(t2 * B.se ** 2 / (t2 + B.se ** 2)); B["lo"], B["hi"] = B.shrunk - 1.96 * B.ssd, B.shrunk + 1.96 * B.ssd; B["named"] = (t2 > 0) & ((B.lo > mu) | (B.hi < mu))
tr = e[["vm", "tau", "turn_cb"]].join(cr[["forty", "ten_yd_split", "vertical", "broad_jump", "combine_weight"]].apply(pd.to_numeric, errors="coerce")).reindex(B.index)
R["corners"] = dict(n=len(B), reps=int(B.n.sum()), mean=float(mu), between_sd=float(t2 ** .5), typical_se=float(B.se.median()), split_half=float(spearmanr(B.odd, B.even, nan_policy="omit")[0]), named=B[B.named].name.tolist(),
                    traits={t: dict(zip(("rho", "p"), map(float, spearmanr(tr[t], B.m, nan_policy="omit"))), n=int(tr[t].notna().sum())) for t in tr})
B.sort_values("shrunk", kind="stable", ascending=False).round(3).to_csv(E.O / "corners.csv"); E.save("couple.json", R); print(R["corners"]); print(B.sort_values("shrunk").to_string())
