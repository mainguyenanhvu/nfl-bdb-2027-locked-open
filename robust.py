"""Half-second result under other definitions. usage: robust.py <Big Data Bowl 2027 parquet folder> <pair table parquet>; writes out/robust.json"""
import numpy as np, pandas as pd
import engine as E, forecast as F

rng = np.random.default_rng(0); R = {}; p, T = F.tracks(); C = F.drill_clouds()


def past(d, g):
    """velocity over the previous 0.2 s, from positions only"""
    dt = (d.t - g.t.shift(2)).dt.total_seconds(); ok = dt.sub(.2).abs() < .03; return ((d.x - g.x.shift(2)) / dt).where(ok), ((d.y - g.y.shift(2)) / dt).where(ok)


def summary(z, S, open_yd=2.0, hi=.9):
    y = (z.sep >= open_yd).to_numpy(int); P = ((S >= open_yd).sum(1) + .5) / (S.shape[1] + 1); f = pd.factorize(z.game_id)[0] % 5; q = np.zeros(len(z))
    for k in range(5): q[f == k] = F.logit(z.loc[f != k, ["yards"]], y[f != k], z.loc[f == k, ["yards"]])
    d, e = (P >= hi) | (P <= 1 - hi), (q >= hi) | (q <= 1 - hi); L = F.ll(P, y) - F.ll(q, y)
    return dict(n=len(z), open=float(y.mean()), logloss_combine=float(F.ll(P, y).mean()), logloss_yards=float(F.ll(q, y).mean()), diff=E.jack(z, E.UNITS, lambda m: L[m].mean()), decided=int(d.sum()), share=float(d.mean()),
                wrong=int((((P >= .5) != y) & d).sum()), yards_decided=int(e.sum()), yards_wrong=int((((q >= .5) != y) & e).sum()))


def run(z, C, h, sel=None):
    memo = {}
    def pool(x, r):
        k = (r, x.season)
        if k not in memo: c = C[h][r]; c = c[c.yr <= x.season]; memo[k] = (c if sel is None else c[sel(c, r)]).reset_index(drop=True)
        return memo[k]
    return F.simulate(z, pool, rng)


z = F.states(T, p, .5); S = run(z, C, .5); R["as_published"] = summary(z, S)
for o in (1.5, 2.5, 3.0): R[f"open_at_{o}"] = summary(z, S, o)
for q in (.8, .95): R[f"decided_at_{q}"] = summary(z, S, 2.0, q)
for s in (2023, 2024, 2025): k = (z.season == s).to_numpy(); R[f"season_{s}"] = summary(z[k].reset_index(drop=True), S[k])
R["route_drills_only"] = summary(z, run(z, C, .5, lambda c, r: ~c.drill.str.contains("GAUNTLET|OVER_|LINE")))
y = (z.sep >= 2).to_numpy(); P = F.chance(S); near = (z.yards < 2).to_numpy(); up, dn = P >= .9, P <= .1
R["disagree"] = {a + b: dict(n=int((i & j).sum()), open=int(y[i & j].sum())) for a, i in (("near_", near), ("far_", ~near)) for b, j in (("called_open", up), ("called_covered", dn), ("undecided", ~up & ~dn))}
T2 = T.sort_values(E.K + ["nfl_id", "time"]).reset_index(drop=True); T2["t"] = T2.time; T2["vx"], T2["vy"] = past(T2, T2.groupby(E.K + ["nfl_id"])); T2["s"] = np.hypot(T2.vx, T2.vy)
load = pd.read_parquet; k = E.KEY + ["drill_name"]; g = load(E.D / "combine_tracking.parquet"); g["t"] = pd.to_datetime(g.time); g = g[g.entity_type == "PLAYER"].sort_values(k + ["t"]).reset_index(drop=True)
vx, vy = past(g, g.groupby(k)); g["s"] = np.hypot(vx, vy); g["dir"] = np.rad2deg(np.arctan2(vx, vy)); g["time"] = g.t
pd.read_parquet = lambda f, columns=None, **a: g.copy() if str(f).endswith("combine_tracking.parquet") else load(f, columns=columns, **a); C2 = F.drill_clouds(); pd.read_parquet = load
z2 = F.states(T2, p, .5).dropna(subset=["wrpx", "cbpx"]).reset_index(drop=True); R["past_positions_only"] = summary(z2, run(z2, C2, .5)); R["past_positions_only"]["right_proj"] = float(((z2.proj >= 2) == (z2.sep >= 2)).mean())
E.save("robust.json", R)
for a, b in R.items(): print(a, b)
