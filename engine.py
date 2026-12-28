"""Head Start: Combine motion limits -> time to reach -> seconds of head start of a rookie receiver over a rookie corner.
usage: engine.py <Big Data Bowl 2027 parquet folder> <pair table parquet>; writes out/*.json, out/reps.parquet, out/engines.parquet"""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
import statsmodels.api as sm
from scipy.optimize import least_squares
from scipy.stats import spearmanr, t as tdist

D, PAIRS = Path(sys.argv[1]), Path(sys.argv[2])
H = Path(__file__).resolve().parent; O = H / "out"
KEY, K = ["event_id", "nfl_id", "attempt"], ["game_id", "play_id"]
HZ = (0.5, 1.0, 1.5, 2.0)
UNITS = ["wr", "cb", "game_id"]
TURN_WR = ["POST_CORNER_ROUTE_RIGHT", "SLOT_SAIL_ROUTE_RIGHT", "DAGGER_ROUTE_LEFT", "CORNER_ROUTE"]
TURN_CB = ["W_DRILL", "TERYL_AUSTIN_DRILL_2"]


def save(name, o):
    (O / name).write_text(json.dumps(o, indent=1, default=float)); print(name, json.dumps(o, default=float)[:1500], flush=True)


def icc(f, col):
    q = f.groupby("nfl_id")[col].agg(["mean", "var", "size"]); q = q[q["size"] > 1]; k = q["size"].mean()
    b, w = k * q["mean"].var(), q["var"].mean()
    return float((b - w) / (b + (k - 1) * w)), len(q)


def engines():
    c = pd.read_parquet(D / "combine_tracking.parquet", columns=KEY + ["time", "entity_type", "drill_type", "drill_name", "s", "dir"])
    c = c[c.entity_type == "PLAYER"]; c["t"] = pd.to_datetime(c.time); c = c.sort_values(KEY + ["t"]).reset_index(drop=True)
    pl = pd.read_parquet(D / "players.parquet").drop_duplicates("nfl_id").set_index("nfl_id")
    R = []
    for k, a in c[c.drill_type == "FORTY_YARD_DASH"].groupby(KEY):
        v = a.s.to_numpy(float); t = (a.t - a.t.iloc[0]).dt.total_seconds().to_numpy(); j = int(v.argmax()); i = max(int((v > .5).argmax()) - 1, 0)
        if len(v) < 30 or j - i < 8: continue
        w = slice(i, j + 1); fun = lambda q: q[0] * (1 - np.exp(-np.maximum(t[w] - q[2], 0) / q[1])) - v[w]
        r = least_squares(fun, [v[j], .8, t[i]], bounds=([5, .2, t[i] - 1], [14, 3, t[i] + 1.5]))
        R.append((k[1], r.x[0], r.x[1], np.sqrt(np.mean(r.fun ** 2))))
    f = pd.DataFrame(R, columns=["nfl_id", "vm", "tau", "rmse"]); ic = {x: icc(f, x) for x in ("vm", "tau")}
    e = f.groupby("nfl_id").agg(vm=("vm", "mean"), tau=("tau", "mean"), n=("tau", "size"))
    e["pos"] = pl.nfl_position.reindex(e.index).fillna("NA"); e["draft_year"] = pl.draft_year.reindex(e.index)
    m, r = e.groupby("pos").tau.transform("mean"), ic["tau"][0]; e["tau"] = m + (e.tau - m) * e.n * r / (1 + (e.n - 1) * r)
    g = c.groupby(KEY); dt = g.t.diff().dt.total_seconds(); dd = (g["dir"].diff() + 180) % 360 - 180
    v = pd.concat([g.s.shift(1), c.s, g.s.shift(-1)], axis=1).mean(axis=1)
    c["cen"] = np.where((v > 3) & dt.between(.05, .15), v * np.abs(np.deg2rad(dd)) / dt, np.nan); rep = {}
    for nm, dr in (("turn_wr", TURN_WR), ("turn_cb", TURN_CB)):
        z = c[c.drill_name.isin(dr)].groupby(["nfl_id", "drill_name"]).cen.quantile(.9).unstack()
        e = e.join(z.median(axis=1).rename(nm), how="left"); a, b = z.notna().sum().nlargest(2).index; y = z[[a, b]].dropna()
        rep[nm] = dict(drills=[a, b], n=len(y), rho=float(spearmanr(y[a], y[b])[0]), median=float(z.median(axis=1).median()))
    e.to_parquet(O / "engines.parquet")
    save("engines.json", dict(attempts=len(f), players=len(e), fit_rmse_median=float(f.rmse.median()), icc=ic, turning=rep,
         by_class={str(int(y)): {p: dict(n=len(q), vm=float(q.vm.median()), tau=float(q.tau.median())) for p, q in x[x.pos.isin(["WR", "CB"])].groupby("pos")}
                   for y, x in e.groupby("draft_year")}))
    return e


def straight(d, v0, vm, tau):
    d, v0, vm, tau = np.broadcast_arrays(*[np.asarray(z, float) for z in (d, v0, vm, tau)]); lo, hi = np.zeros(d.shape), np.full(d.shape, 20.)
    for _ in range(40):
        m = (lo + hi) / 2; x = vm * m - (vm - np.minimum(v0, vm)) * tau * (1 - np.exp(-m / tau))
        lo = np.where(x < d, m, lo); hi = np.where(x < d, hi, m)
    return (lo + hi) / 2


def reach(x, y, vx, vy, tx, ty, E):
    """turn first (time = speed x angle / turning limit), then accelerate in a straight line; speed not pointed at the spot is lost"""
    s = np.hypot(vx, vy); dx, dy = tx - x, ty - y
    th = np.abs(np.arctan2(vx * dy - vy * dx, vx * dx + vy * dy)); th = np.where(s < .5, 0, th); tt = s * th / E["turn"]
    return tt + straight(np.hypot(dx - vx * tt / 2, dy - vy * tt / 2), np.maximum(0, s * np.cos(th)), E["vm"], E["tau"])


def reps(e):
    p = pd.read_parquet(PAIRS).reset_index(drop=True); p["rep"] = p.index
    ids = sorted(set(p.wr) | set(p.cb)); keys = p[K].drop_duplicates(); T = []
    for y in (2023, 2024, 2025):
        t = pq.read_table(D / f"game_tracking_{y}.parquet", columns=K + ["nfl_id", "time", "x", "y", "s", "dir", "event"], filters=[("nfl_id", "in", ids)]).to_pandas()
        T.append(t.merge(keys, on=K))
    T = pd.concat(T); T["time"] = pd.to_datetime(T.time); a = np.deg2rad(T["dir"].astype(float))
    T["vx"], T["vy"] = T.s * np.sin(a), T.s * np.cos(a)
    ev = T[T.event.isin(["ball_snap", "pass_forward"])].groupby(K + ["event"]).time.min().unstack().dropna().reset_index()
    T = T.drop_duplicates(K + ["nfl_id", "time"]); X = []
    for h in HZ:
        q = ev[ev.pass_forward - pd.Timedelta(seconds=h) >= ev.ball_snap].copy(); q["tb"] = q.pass_forward - pd.Timedelta(seconds=h)
        t = T.merge(q[K + ["tb", "pass_forward"]], on=K); t["g"] = (t.time - t.tb).abs()
        st = t[t.g <= pd.Timedelta(milliseconds=60)].sort_values("g", kind="stable").drop_duplicates(K + ["nfl_id"])
        en = t[t.time == t.pass_forward].drop_duplicates(K + ["nfl_id"]); z = p.copy()
        for r in ("wr", "cb"):
            z = z.merge(st[K + ["nfl_id", "x", "y", "vx", "vy"]].rename(columns=dict(nfl_id=r, x=r + "x", y=r + "y", vx=r + "vx", vy=r + "vy")), on=K + [r])
            z = z.merge(en[K + ["nfl_id", "x", "y"]].rename(columns=dict(nfl_id=r, x=r + "ex", y=r + "ey")), on=K + [r])
        z["h"] = h; X.append(z)
    X = pd.concat(X, ignore_index=True).dropna(subset=["wrvx", "wrvy", "cbvx", "cbvy"]).reset_index(drop=True)
    u = {r: e.reindex(p[r].unique()) for r in ("wr", "cb")}
    med = {r: dict(vm=float(u[r].vm.median()), tau=float(u[r].tau.median()), turn=float(u[r]["turn_" + r].median())) for r in ("wr", "cb")}
    return p, X, med


def own(e, ids, r, med, idmap=None):
    i = ids if idmap is None else ids.map(idmap); g = lambda c, d: i.map(e[c]).fillna(d).to_numpy(float)
    return dict(vm=g("vm", med[r]["vm"]), tau=g("tau", med[r]["tau"]), turn=g("turn_wr", med[r]["turn"]) if r == "wr" else med[r]["turn"])


def head(X, Ew, Ec, tx="wrex", ty="wrey"):
    f = lambda r, E: reach(*(X[r + c].to_numpy(float) for c in ("x", "y", "vx", "vy")), X[tx].to_numpy(float), X[ty].to_numpy(float), E)
    return f("cb", Ec) - f("wr", Ew)


def oof(A, y, g):
    A = np.column_stack([np.ones(len(y)), A]); f = pd.factorize(g)[0] % 5; p = np.zeros(len(y))
    for k in range(5): p[f == k] = A[f == k] @ np.linalg.lstsq(A[f != k], y[f != k], rcond=None)[0]
    return p


def r2(A, y, g): return float(1 - ((y - oof(A, y, g)) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def ols(A, y): return np.linalg.lstsq(np.column_stack([np.ones(len(y)), A]), y, rcond=None)[0]


def jack(x, gs, fn):
    """multiway jackknife (inclusion-exclusion over the units the reps share); fn(mask) -> estimate"""
    est, v, n = float(fn(np.ones(len(x), bool))), 0., []
    for k in range(1, len(gs) + 1):
        for s in itertools.combinations(gs, k):
            c = x.groupby(list(s), sort=False).ngroup().to_numpy(); m = c.max() + 1; q = np.array([fn(c != j) for j in range(m)])
            v += (-1) ** (k + 1) * (m - 1) / m * ((q - q.mean()) ** 2).sum(); n += [m] if k == 1 else []
    if v <= 0: return est, None
    w = float(tdist.ppf(.975, min(n) - 1) * v ** .5); return est, [est - w, est + w]


def mixed(y, wr, cb):
    d = pd.DataFrame(dict(y=np.asarray(y, float), wr=np.asarray(wr).astype(str), cb=np.asarray(cb).astype(str), one=1))
    m = sm.MixedLM.from_formula("y ~ 1", groups="one", re_formula="0", vc_formula={"wr": "0 + C(wr)", "cb": "0 + C(cb)"}, data=d).fit(reml=True, method=["lbfgs", "powell"])
    vc = dict(zip(m.model.exog_vc.names, map(float, m.vcomp))); Z, G, lab = [], [], []
    for nm in ("wr", "cb"):
        c, u = pd.factorize(d[nm]); Z.append(np.eye(len(u))[c]); G += [max(vc[nm], 1e-9)] * len(u); lab += [(nm, q) for q in u]
    Z = np.hstack(Z); C = np.linalg.inv(Z.T @ Z / m.scale + np.diag(1 / np.array(G))); u = C @ Z.T @ (d.y - m.fe_params.iloc[0]).to_numpy() / m.scale
    return vc, float(m.scale), pd.DataFrame(dict(kind=[a for a, _ in lab], id=[b for _, b in lab], u=u, se=np.sqrt(np.diag(C)), n=Z.sum(0)))


def control(e, X, med):
    cr = pd.read_parquet(D / "combine_results.parquet").drop_duplicates("nfl_id").set_index("nfl_id"); o = {}; bad = []
    for nm, d, col in (("K1", 40, "forty"), ("K1b_10yd", 10, "ten_yd_split")):
        off = pd.to_numeric(cr[col], errors="coerce").reindex(e.index); q = (pd.Series(straight(d, 0, e.vm, e.tau), e.index) - off).dropna()
        o[nm] = dict(n=len(q), rho=float(spearmanr(q + off[q.index], off[q.index])[0]), offset=float(q.median()), abs_err=float((q - q.median()).abs().median()))
    if o["K1"]["rho"] < .9 or o["K1"]["abs_err"] > .2: bad.append("K1")
    E = med["wr"]; F = dict(E, vm=1.05 * E["vm"]); rng = np.random.default_rng(0); a = rng.normal(0, 4, (1000, 4)); t = rng.normal(0, 8, (1000, 2)); mir = a * [1, -1, 1, -1]
    s = lambda q, E, sg: reach(q[:, 0], q[:, 1], q[:, 2], q[:, 3], t[:, 0], sg * t[:, 1], E); gain = s(a, E, 1) - s(a, F, 1)
    o["K2"] = dict(max_abs=float(np.abs(s(mir, E, -1) - s(a, E, 1)).max()), faster_min=float(gain.min()), faster_mean=float(gain.mean()))
    if o["K2"]["max_abs"] > 1e-6 or o["K2"]["faster_min"] <= 0: bad.append("K2")
    x = X[X.h == 1.0].iloc[:1000].reset_index(drop=True); B = x[["H", "L"]].to_numpy(float); hits, wid = [], []
    for sd in range(20):
        y = 1 + 3 * B[:, 0] + 6 * B[:, 1] + np.random.default_rng(sd).normal(0, 1.5, len(x)); est, ci = jack(x, UNITS, lambda m: ols(B[m], y[m])[2])
        if ci: hits.append(ci[0] <= 6 <= ci[1]); wid.append(ci[1] - ci[0])
    o["K3"] = dict(planted=6.0, sims=len(hits), coverage=float(np.mean(hits)), median_width=float(np.median(wid)))
    if o["K3"]["coverage"] < .85: bad.append("K3")
    r = np.random.default_rng(1); w, i = np.unique(x.wr, return_inverse=True); uw = r.normal(0, .5, len(w))
    b = mixed(uw[i] + r.normal(0, 1, len(x)), x.wr, x.cb)[2]; b = b[b.kind == "wr"].set_index("id").u.reindex(w.astype(str)).to_numpy(); k = np.bincount(i) >= 10
    o["K4"] = dict(corr=float(np.corrcoef(b, uw)[0, 1]), corr_10plus_reps=float(np.corrcoef(b[k], uw[k])[0, 1]), receivers=len(w))
    if o["K4"]["corr"] < .7: bad.append("K4")
    o["line"] = "CONTROL PASS" if not bad else "CONTROL FAIL " + ",".join(bad); save("control.json", o)


SETS = dict(yards=["dist"], two_distances=["d_wr", "d_cb"], head_start=["H"], head_start_own=["H", "L"], distances_plus_head_start=["d_wr", "d_cb", "H"],
            velocity_both=["cv_both"], velocity_corner_to_spot=["cv_cb"], velocity_corner_plus_head_start=["cv_cb", "H"],
            forecast_head_start=["Hf"], forecast_velocity=["cv_both", "dist"], forecast_velocity_plus_head_start=["cv_both", "dist", "Hf"])
PAIRED = (("head_start", "yards"), ("head_start", "velocity_corner_to_spot"), ("velocity_corner_plus_head_start", "velocity_corner_to_spot"),
          ("forecast_velocity_plus_head_start", "forecast_velocity"), ("head_start_own", "head_start"))


def horizon(x, e, med, rng):
    y = x.sep.to_numpy(float); g = x.game_id; cap = y <= np.quantile(y, .99); V = {k: x[c].to_numpy(float) for k, c in SETS.items()}
    o = dict(n=len(x), r2={k: r2(v, y, g) for k, v in V.items()}, r2_without_top1pct={k: r2(v[cap], y[cap], g[cap]) for k, v in V.items()},
             spearman={k: float(spearmanr(V[k][:, 0], y)[0]) for k, c in SETS.items() if len(c) == 1}, gain_ci={})
    P = {k: (y - oof(v, y, g)) ** 2 for k, v in V.items()}; tot = (y - y.mean()) ** 2
    for a, b in PAIRED: o["gain_ci"][a + " minus " + b] = jack(x, UNITS, lambda m: (P[b][m] - P[a][m]).sum() / tot[m].sum())
    A = x[["H", "L"]].to_numpy(float); est, ci = jack(x, UNITS, lambda m: ols(A[m], y[m])[2] / 10); lo, hi = np.percentile(x.L, [5, 95]); perm = []
    for _ in range(200):
        mp = {r: dict(zip(x[r].unique(), rng.permutation(x[r].unique()))) for r in ("wr", "cb")}
        Lp = head(x, own(e, x.wr, "wr", med, mp["wr"]), own(e, x.cb, "cb", med, mp["cb"])) - x.H; perm.append(ols(np.c_[x.H, Lp], y)[2] / 10)
    pm = float(np.mean(perm))
    o["own_legs"] = dict(slope_yd_per_tenth=est, ci=ci, sd=float(x.L.std()), p5=lo, p95=hi, range_s=hi - lo, bound_yd=max(map(abs, ci)) * 10 * (hi - lo) if ci else None,
                         perm_mean=pm, perm_p=(1 + sum(abs(q - pm) >= abs(est - pm) for q in perm)) / 201)
    o["yd_per_tenth_of_head_start"] = jack(x, UNITS, lambda m: ols(A[m, 0], y[m])[1] / 10)
    return o


def main():
    O.mkdir(exist_ok=True); e = engines(); p, X, med = reps(e)
    X["H"] = head(X, med["wr"], med["cb"]); X["L"] = head(X, own(e, X.wr, "wr", med), own(e, X.cb, "cb", med)) - X.H
    X["dist"] = np.hypot(X.wrx - X.cbx, X.wry - X.cby); X["d_wr"] = np.hypot(X.wrx - X.wrex, X.wry - X.wrey); X["d_cb"] = np.hypot(X.cbx - X.wrex, X.cby - X.wrey)
    for r in ("wr", "cb"): X[r + "px"], X[r + "py"] = X[r + "x"] + X.h * X[r + "vx"], X[r + "y"] + X.h * X[r + "vy"]
    X["cv_both"] = np.hypot(X.wrpx - X.cbpx, X.wrpy - X.cbpy); X["cv_cb"] = np.hypot(X.cbpx - X.wrex, X.cbpy - X.wrey); X["Hf"] = head(X, med["wr"], med["cb"], "wrpx", "wrpy")
    X.to_parquet(O / "reps.parquet"); control(e, X, med)
    d = (X.sep - np.hypot(X.wrex - X.cbex, X.wrey - X.cbey)).abs(); rng = np.random.default_rng(0)
    R = dict(limits=med, reps=len(p), receivers=int(p.wr.nunique()), corners=int(p.cb.nunique()), games=int(p.game_id.nunique()), sep_check_max_abs=float(d.max()), sep_max=float(p.sep.max()), horizons={})
    for h in HZ: R["horizons"][str(h)] = horizon(X[X.h == h].reset_index(drop=True), e, med, rng); print(h, json.dumps(R["horizons"][str(h)], default=float), flush=True)
    x = X[X.h == 1.0].reset_index(drop=True); y = x.sep.to_numpy(float); sw = {}
    for nm, fs in (("turn", (.5, .7, .85, 1, 1.25, 1.5, 2)), ("vm", (.7, .8, .9, 1, 1.1, 1.25, 1.5)), ("tau", (.5, .7, 1, 1.5, 2))):
        sw[nm] = {str(f): r2(head(x, *({**med[r], nm: f * med[r][nm]} for r in ("wr", "cb"))), y, x.game_id) for f in fs}
    sw["no_turning_cost"] = r2(head(x, *({**med[r], "turn": 1e6} for r in ("wr", "cb"))), y, x.game_id); R["sweep_1s"] = sw
    save("edge.json", R); print("sweep", json.dumps(sw))


if __name__ == "__main__": main()
