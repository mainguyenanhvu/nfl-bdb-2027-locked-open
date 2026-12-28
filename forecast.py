"""Chance that the receiver is open at the throw, from two velocities and Combine drill movement only.
usage: forecast.py <Big Data Bowl 2027 parquet folder> <pair table parquet>; needs out/reps.parquet of engine.py; writes out/forecast.json, out/forecast.parquet, out/clouds.npz"""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import engine as E

HS = [round(.1 * i, 1) for i in range(1, 21)]
ND, OPEN = 2000, 2.0


def drill_clouds():
    c = pd.read_parquet(E.D / "combine_tracking.parquet", columns=["draft_year", "entity_type", "drill_type", "drill_name", "time", "x", "y", "s", "dir"] + E.KEY)
    c = c[(c.entity_type == "PLAYER") & c.drill_type.isin(["SKILL_DRILLS_WR", "SKILL_DRILLS_DB"])]; c["t"] = pd.to_datetime(c.time)
    pos = pd.read_parquet(E.D / "players.parquet").drop_duplicates("nfl_id").set_index("nfl_id").nfl_position; c["pos"] = c.nfl_id.map(pos)
    c = c[((c.pos == "WR") & (c.drill_type == "SKILL_DRILLS_WR")) | ((c.pos == "CB") & (c.drill_type == "SKILL_DRILLS_DB"))]
    k = E.KEY + ["drill_name"]; c = c.sort_values(k + ["t"]).reset_index(drop=True); g = c.groupby(k)
    on = c.s > 1; first, last = c.t.where(on).groupby([c[q] for q in k]).transform("min"), c.t.where(on).groupby([c[q] for q in k]).transform("max"); a = np.deg2rad(c["dir"].astype(float)); C = {}
    for h in HS:
        n = round(h * 10); tt = g.t.shift(-n); ok = ((tt - c.t).dt.total_seconds().sub(h).abs() < .06) & (c.t >= first) & (tt <= last) & c["dir"].notna()
        dx, dy = g.x.shift(-n) - c.x, g.y.shift(-n) - c.y; ux, uy = np.sin(a), np.cos(a)
        d = pd.DataFrame(dict(id=c.nfl_id, yr=c.draft_year, pos=c.pos, drill=c.drill_name, s=c.s, al=dx * ux + dy * uy - c.s * h, la=dx * uy - dy * ux))[ok].dropna()
        C[h] = {r: d[d.pos == p].sort_values("s", kind="stable").reset_index(drop=True) for r, p in (("wr", "WR"), ("cb", "CB"))}
    return C


def draw(cl, s, rng, need=300):
    """departures (along, across) of drill frames whose speed is near s; the side of the turn is random"""
    S = cl.s.to_numpy(); w = .75
    while True:
        i, j = np.searchsorted(S, [s - w, s + w])
        if j - i >= min(need, len(S)): break
        w *= 1.5
    q = rng.integers(i, j, ND); return cl.al.to_numpy()[q], cl.la.to_numpy()[q] * rng.choice([-1, 1], ND)


def place(r, x, al, la):
    vx, vy = getattr(x, r + "vx"), getattr(x, r + "vy"); s = max(np.hypot(vx, vy), 1e-6); ux, uy = vx / s, vy / s
    return getattr(x, r + "px") + al * ux + la * uy, getattr(x, r + "py") + al * uy - la * ux


def simulate(X, pool, rng):
    """pool(row, role) -> cloud table; returns separations at the throw, one row of draws per rep"""
    S = np.empty((len(X), ND), np.float32)
    for n, x in enumerate(X.itertuples()):
        a, b = (place(r, x, *draw(pool(x, r), getattr(x, r + "s"), rng)) for r in ("wr", "cb")); S[n] = np.hypot(a[0] - b[0], a[1] - b[1])
    return S


def chance(S): return ((S >= OPEN).sum(1) + .5) / (S.shape[1] + 1)


def ll(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def logit(tr, y, te): return LogisticRegression(C=1e4, max_iter=500).fit(tr, y).predict_proba(te)[:, 1] if 0 < y.sum() < len(y) else np.full(len(te), (y.sum() + .5) / (len(y) + 1))


def states(T, p, h):
    """state h seconds before the throw and position at the throw, for both players"""
    q = T.merge(p[E.K + ["tsnap", "tthrow"]], on=E.K); q = q[q.tthrow - pd.to_timedelta(h, unit="s") >= q.tsnap]
    lag = (q.tthrow - q.time).dt.total_seconds(); st = q[(lag - h).abs() < .051].assign(g=(lag - h).abs()).sort_values("g", kind="stable").drop_duplicates(E.K + ["nfl_id"]); en = q[lag == 0].drop_duplicates(E.K + ["nfl_id"]); z = p.copy()
    for r in ("wr", "cb"):
        z = z.merge(st[E.K + ["nfl_id", "x", "y", "vx", "vy", "s"]].rename(columns={"nfl_id": r, **{c: r + c for c in ("x", "y", "vx", "vy", "s")}}), on=E.K + [r])
        z = z.merge(en[E.K + ["nfl_id", "x", "y"]].rename(columns={"nfl_id": r, "x": r + "ex", "y": r + "ey"}), on=E.K + [r])
        z[r + "px"], z[r + "py"] = z[r + "x"] + h * z[r + "vx"], z[r + "y"] + h * z[r + "vy"]
        ux, uy = z[r + "vx"] / z[r + "s"].clip(lower=1e-6), z[r + "vy"] / z[r + "s"].clip(lower=1e-6); dx, dy = z[r + "ex"] - z[r + "px"], z[r + "ey"] - z[r + "py"]
        z[r + "al"], z[r + "la"] = dx * ux + dy * uy, dx * uy - dy * ux
    z["yards"] = np.hypot(z.wrx - z.cbx, z.wry - z.cby); z["proj"] = np.hypot(z.wrpx - z.cbpx, z.wrpy - z.cbpy)
    return z.dropna(subset=["wrvx", "cbvx"]).sort_values(["game_id", "play_id", "wr", "cb"]).reset_index(drop=True)


def tracks():
    p = pd.read_parquet(E.PAIRS).reset_index(drop=True); ids = sorted(set(p.wr) | set(p.cb)); keys = p[E.K].drop_duplicates(); T = []
    for y in (2023, 2024, 2025):
        t = E.pq.read_table(E.D / f"game_tracking_{y}.parquet", columns=E.K + ["nfl_id", "time", "x", "y", "s", "dir", "event"], filters=[("nfl_id", "in", ids)]).to_pandas(); T.append(t.merge(keys, on=E.K))
    T = pd.concat(T); T["time"] = pd.to_datetime(T.time); a = np.deg2rad(T["dir"].astype(float)); T["vx"], T["vy"] = T.s * np.sin(a), T.s * np.cos(a)
    ev = T[T.event.isin(["ball_snap", "pass_forward"])].groupby(E.K + ["event"]).time.min().unstack().dropna().rename(columns=dict(ball_snap="tsnap", pass_forward="tthrow")).reset_index()
    return p.merge(ev, on=E.K), T.drop_duplicates(E.K + ["nfl_id", "time"])


def main():
    rng = np.random.default_rng(0); C = drill_clouds(); p, T = tracks(); R = dict(open_yd=OPEN, draws=ND, frames={r: {str(h): len(C[h][r]) for h in (.5, 1., 2.)} for r in ("wr", "cb")}, drill_players={r: int(C[1.0][r].id.nunique()) for r in ("wr", "cb")}, by_h={}); keep = []
    memo = {}
    def combine(h):
        def f(x, r):
            k = (h, r, x.season)
            if k not in memo: memo[k] = C[h][r][C[h][r].yr <= x.season].reset_index(drop=True)
            return memo[k]
        return f
    for h in HS:
        z = states(T, p, h); y = (z.sep >= OPEN).to_numpy(int); S = simulate(z, combine(h), rng); z["p_combine"] = chance(S); f = pd.factorize(z.game_id)[0] % 5
        for nm, cols in (("p_yards", ["yards"]), ("p_proj", ["proj"])):
            z[nm] = 0.
            for k in range(5): z.loc[f == k, nm] = logit(z.loc[f != k, cols], y[f != k], z.loc[f == k, cols])
        z["h"] = h; dec = {}
        for nm in ("p_combine", "p_yards", "p_proj"):
            q = z[nm].to_numpy(); d = (q >= .9) | (q <= .1); dec[nm] = dict(share=float(d.mean()), right=float(((q >= .5) == y)[d].mean()) if d.any() else None, n=int(d.sum()), n_open=int((q >= .9).sum()), right_open=float(y[q >= .9].mean()) if (q >= .9).any() else None, n_closed=int((q <= .1).sum()), right_closed=float(1 - y[q <= .1].mean()) if (q <= .1).any() else None)
        o = dict(n=len(z), open=float(y.mean()), logloss={nm: float(ll(z[nm].to_numpy(), y).mean()) for nm in ("p_combine", "p_yards", "p_proj")}, right={"proj": float(((z.proj >= OPEN) == y).mean()), "yards": float(((z.yards >= OPEN) == y).mean()), "p_combine": float(((z.p_combine >= .5) == y).mean()), "p_yards": float(((z.p_yards >= .5) == y).mean())}, decided=dec)
        o["coverage"] = {str(c): float(((z.sep >= np.quantile(S, (1 - c) / 2, axis=1)) & (z.sep <= np.quantile(S, (1 + c) / 2, axis=1))).mean()) for c in (.5, .8, .95)}
        if h in E.HZ:
            L = {nm: ll(z[nm].to_numpy(), y) for nm in ("p_combine", "p_yards", "p_proj")}
            pools = {r: [pd.DataFrame(dict(s=z[r + "s"], al=z[r + "al"], la=z[r + "la"]))[f != k].sort_values("s", kind="stable").reset_index(drop=True) for k in range(5)] for r in ("wr", "cb")}; fd = dict(zip(z.index, f)); z["p_game"] = 0.
            z["p_game"] = chance(simulate(z, lambda x, r: pools[r][fd[x.Index]], rng)); L["p_game"] = ll(z.p_game.to_numpy(), y)
            ow = {(r, i): q.reset_index(drop=True) for r in ("wr", "cb") for i, q in C[h][r].groupby("id")}; z["p_own"] = chance(simulate(z, lambda x, r: ow.get((r, getattr(x, r)), combine(h)(x, r)), rng)); L["p_own"] = ll(z.p_own.to_numpy(), y); o["own_cloud_reps"] = float(np.mean([("wr", a) in ow and ("cb", b) in ow for a, b in zip(z.wr, z.cb)]))
            L["rate"] = np.concatenate([[0.]] * 0 + [ll(np.array([y[f != f[i]].mean()]), y[i:i + 1]) for i in range(len(y))]); o["logloss"].update({k: float(v.mean()) for k, v in L.items()})
            o["diff"] = {f"{a} minus {b}": E.jack(z, E.UNITS, lambda m: (L[a] - L[b])[m].mean()) for a, b in (("p_combine", "p_yards"), ("p_combine", "p_proj"), ("p_combine", "p_game"), ("p_own", "p_combine"), ("p_combine", "rate"))}
            ks = [5, 10, 20, 40, 80, 160, 320, 640]; cur = {}
            for nm, col in (("yards", "yards"), ("proj", "proj")):
                M = np.zeros((len(ks), len(z)))
                for a, k in enumerate(ks):
                    for d in range(60):
                        for v in range(5): tr = rng.choice(np.flatnonzero(f != v), k, replace=False); te = f == v; M[a, te] += ll(logit(z.loc[tr, [col]], y[tr], z.loc[te, [col]]), y[te]) / 60
                cur[nm] = {str(k): float(M[a].mean()) for a, k in enumerate(ks)}
                lc = L["p_combine"]; u, gi = np.unique(z.game_id, return_inverse=True); be = []
                for b in range(1000): w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[gi]; m = M @ w <= lc @ w; be.append(ks[int(m.argmax())] if m.any() else np.inf)
                m = M.mean(1) <= lc.mean(); cur[nm + "_breakeven"] = ks[int(m.argmax())] if m.any() else None; cur[nm + "_breakeven_q"] = [None if np.isinf(q) else float(q) for q in np.quantile(be, [.025, .5, .975], method="nearest")]
            o["learning"] = cur
        R["by_h"][str(h)] = o; keep.append(z); print(h, json.dumps(o, default=float), flush=True)
    A = pd.concat(keep, ignore_index=True); A.drop(columns=["tsnap", "tthrow"]).to_parquet(E.O / "forecast.parquet")
    E.save("forecast.json", R)


if __name__ == "__main__": main()
