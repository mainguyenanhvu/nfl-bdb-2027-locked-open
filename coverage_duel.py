"""Coverage Duel: a tracked rookie wide receiver against the tracked rookie corner assigned to him in man coverage.

Unit = (receiver, corner, play) on a regular-season pass play: the receiver runs a route, the corner has coverage
assignment MAN, both are drill-tracked at the Combine, and the pair is matched before the outcome: at the snap the
corner is the nearest tracked rookie man corner to the receiver, aligned over him (|dy| < 3 yd, |dx| < 12 yd).
Outcome (pre-registered, primary): the receiver wins the rep = 1 if the receiver-corner distance at the throw
(pass_forward frame) is >= 2.0 yd. Secondary: that separation in yards.
Covariate = difference of Combine-tracking traits (x/y path steps; never `dis`):
  receiver burst = peak speed over the first 10 yd of path in the forty (z within WR);
  corner   burst = same (z within CB);       trait_diff = wr_burst_z - cb_burst_z   (primary, pre-registered)
  corner   break = mean speed over the 1.0 s after the 90-degree break in BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL
                   (break frame = first frame whose heading is > 45 deg off the back-pedal heading; z within CB);
                   trait_diff_break = wr_burst_z - cb_break_z (secondary).
Model: Bradley-Terry style logistic, P(receiver wins) = expit(fixed + b*trait_diff + u_wr - v_cb + g_game), identities and
games shrunk with one ridge penalty chosen by grouped CV over games; fixed = down, distance, cushion at snap, time to
throw, route. Inference: two-way (receiver, corner) cluster bootstrap and a shuffled-trait null. Weekly replay: 2025
weeks 2-18, expanding window, held-out log loss traits+identities vs identities. Observational; a forecast, not a cause.
usage: coverage_duel.py <data dir> <out dir> [n_boot] [n_null]
"""
import json, os, resource, sys, time, warnings
import numpy as np, pandas as pd, pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit
warnings.filterwarnings("ignore")
T0 = time.time()
D, O = sys.argv[1:3]
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
NN = int(sys.argv[4]) if len(sys.argv) > 4 else 200
SMOKE = float(os.environ.get("SMOKE_FRAC", "1") or 1)
rng = np.random.default_rng(20261218)
SEP_WIN, DY_MAX, DX_MAX = 2.0, 3.0, 12.0
stage = {}
def mark(k): stage[k] = round(time.time() - T0, 1); print(f"[{stage[k]:7.1f}s] {k}", flush=True)

# ------------------------------------------------------------------ Combine traits (x/y path steps)
ct = pd.read_parquet(f"{D}/combine_tracking.parquet", columns=["event_id", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "x", "y"])
ct = ct[(ct.entity_type == "PLAYER") & (ct.drill_type.eq("FORTY_YARD_DASH") | ct.drill_name.eq("BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"))].copy()
ct["time"] = pd.to_datetime(ct.time); ct = ct.sort_values(["event_id", "time"])
g = ct.groupby("event_id")
ct["dx"] = g.x.diff(); ct["dy"] = g.y.diff()
ct["step"] = np.hypot(ct.dx, ct.dy); ct["dt"] = g.time.diff().dt.total_seconds()
ct["v"] = (ct.step / ct.dt).where(ct.dt > 0)
ct["vs"] = ct.groupby("event_id").v.transform(lambda s: s.rolling(3, center=True, min_periods=2).mean())
def forty(x):
    v = x.vs.to_numpy(); st = x.step.fillna(0).to_numpy()
    mv = np.flatnonzero(np.nan_to_num(v) > 1.0)
    if not len(mv): return np.nan
    s0 = max(mv[0] - 1, 0); cum = np.cumsum(st[s0 + 1:]); k10 = np.flatnonzero(cum >= 10)
    if not len(k10): return np.nan
    seg = v[s0 + 1: s0 + 2 + k10[0]]
    return float(np.nanmax(seg)) if np.isfinite(seg).any() else np.nan
def brk(x):
    v = np.nan_to_num(x.vs.to_numpy()); tt = (x.time - x.time.iloc[0]).dt.total_seconds().to_numpy()
    hd = np.arctan2(x.dy.to_numpy(), x.dx.to_numpy())
    mv = np.flatnonzero(v > 1.5)
    if len(mv) < 8: return np.nan
    s0 = mv[0]; ref = s0 + np.flatnonzero(tt[s0:] - tt[s0] <= 0.6)
    if len(ref) < 3: return np.nan
    h0 = np.angle(np.nanmean(np.exp(1j * hd[ref])))
    dev = np.abs(np.angle(np.exp(1j * (hd - h0))))
    cand = np.flatnonzero((np.arange(len(v)) > ref[-1]) & (dev > np.pi / 4) & (v > 0.5))
    if not len(cand): return np.nan
    kb = cand[0]; post = np.flatnonzero((tt > tt[kb]) & (tt <= tt[kb] + 1.0))
    if len(post) < 5: return np.nan
    return float(v[post].mean())
f40 = ct[ct.drill_type == "FORTY_YARD_DASH"].groupby(["nfl_id", "event_id"])[["vs", "step"]].apply(forty).rename("pk10").reset_index()
burst = f40[f40.pk10.between(4, 12)].groupby("nfl_id").pk10.max()
fb = ct[ct.drill_name == "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"].groupby(["nfl_id", "event_id"])[["vs", "time", "dx", "dy"]].apply(brk).rename("brk").reset_index()
brkv = fb[fb.brk.between(1, 10)].groupby("nfl_id").brk.max()
pl = pd.read_parquet(f"{D}/players.parquet", columns=["nfl_id", "display_name", "nfl_position", "draft_year"])
W = pl[pl.nfl_position == "WR"].copy(); C = pl[pl.nfl_position == "CB"].copy()
z = lambda s: (s - s.mean()) / s.std()
W["burst"] = W.nfl_id.map(burst); W["burst_z"] = z(W.burst)
C["burst"] = C.nfl_id.map(burst); C["burst_z"] = z(C.burst)
C["brk"] = C.nfl_id.map(brkv); C["brk_z"] = z(C.brk)
trait_n = {"wr_burst": int(W.burst.notna().sum()), "cb_burst": int(C.burst.notna().sum()), "cb_break": int(C.brk.notna().sum()),
           "cb_burst_break_r": float(C[["burst", "brk"]].corr().iloc[0, 1])}
print("traits", trait_n, flush=True)
mark("traits")

# ------------------------------------------------------------------ man-coverage co-play pairs
PP = pd.read_parquet(f"{D}/player_play.parquet", columns=["game_id", "play_id", "nfl_id", "team_abbr", "possession_team", "down", "yards_to_go",
                     "play_direction", "route_ran", "coverage_assignment", "dropback_duration", "pass_result", "target"])
G = pd.read_parquet(f"{D}/games.parquet", columns=["game_id", "season", "season_type", "week"])
PP = PP.merge(G[G.season_type == "REG"], on="game_id")
wr = PP[PP.nfl_id.isin(W.nfl_id) & (PP.team_abbr == PP.possession_team) & PP.route_ran.notna()]
cb = PP[PP.nfl_id.isin(C.nfl_id) & (PP.team_abbr != PP.possession_team) & (PP.coverage_assignment == "MAN")]
pairs = wr[["game_id", "play_id", "nfl_id", "season", "week", "down", "yards_to_go", "play_direction", "route_ran", "dropback_duration", "target"]].rename(
    columns={"nfl_id": "wr"}).merge(cb[["game_id", "play_id", "nfl_id"]].rename(columns={"nfl_id": "cb"}), on=["game_id", "play_id"])
if SMOKE < 1:
    gk = pairs.game_id.drop_duplicates(); keep = set(gk.sample(frac=SMOKE, random_state=1))
    print(f"SMOKE_ROWS={int(pairs.game_id.isin(keep).sum())}/{len(pairs)}", flush=True); pairs = pairs[pairs.game_id.isin(keep)]
n_pairs = len(pairs); print("man co-play pairs", n_pairs, flush=True)
mark("pairs")

# ------------------------------------------------------------------ tracking at snap and throw
ids = sorted(set(pairs.wr) | set(pairs.cb)); keys = pairs[["game_id", "play_id"]].drop_duplicates()
trk = []
for yr in (2023, 2024, 2025):
    t = pq.read_table(f"{D}/game_tracking_{yr}.parquet", columns=["game_id", "play_id", "nfl_id", "time", "x", "y", "event"],
                      filters=[("nfl_id", "in", ids)]).to_pandas()
    trk.append(t.merge(keys, on=["game_id", "play_id"]))
trk = pd.concat(trk, ignore_index=True); trk["time"] = pd.to_datetime(trk.time)
ev = trk[trk.event.isin(["ball_snap", "pass_forward"])].groupby(["game_id", "play_id", "event"]).time.min().unstack()
ev = ev.dropna(subset=["ball_snap"]).reset_index()
SN = trk.merge(ev[["game_id", "play_id", "ball_snap"]], left_on=["game_id", "play_id", "time"], right_on=["game_id", "play_id", "ball_snap"])[["game_id", "play_id", "nfl_id", "x", "y"]]
TH = trk.merge(ev[["game_id", "play_id", "pass_forward"]].dropna(), left_on=["game_id", "play_id", "time"], right_on=["game_id", "play_id", "pass_forward"])[["game_id", "play_id", "nfl_id", "x", "y"]]
SN = SN.drop_duplicates(["game_id", "play_id", "nfl_id"]); TH = TH.drop_duplicates(["game_id", "play_id", "nfl_id"])
ev["tt"] = (ev.pass_forward - ev.ball_snap).dt.total_seconds()
mark(f"tracking rows {len(trk)}")
del trk
PK = ["game_id", "play_id", "wr", "cb"]
p = pairs.merge(SN.rename(columns={"nfl_id": "wr", "x": "xw0", "y": "yw0"}), on=["game_id", "play_id", "wr"])
p = p.merge(SN.rename(columns={"nfl_id": "cb", "x": "xc0", "y": "yc0"}), on=["game_id", "play_id", "cb"])
n_tracked = len(p)
p["dx0"] = (p.xc0 - p.xw0).abs(); p["dy0"] = (p.yc0 - p.yw0).abs(); p["d0"] = np.hypot(p.dx0, p.dy0)
p = p[(p.dy0 < DY_MAX) & (p.dx0 < DX_MAX)]
p = p.sort_values("d0", kind="stable").drop_duplicates(["game_id", "play_id", "wr"]).drop_duplicates(["game_id", "play_id", "cb"])   # one corner per receiver and v.v.
n_aligned = len(p)
p = p.merge(ev[["game_id", "play_id", "tt"]], on=["game_id", "play_id"])
p = p.merge(TH.rename(columns={"nfl_id": "wr", "x": "xw1", "y": "yw1"}), on=["game_id", "play_id", "wr"])
p = p.merge(TH.rename(columns={"nfl_id": "cb", "x": "xc1", "y": "yc1"}), on=["game_id", "play_id", "cb"])
p = p[p.tt.between(0.5, 8)]
n_thrown = len(p)
p["sep"] = np.hypot(p.xw1 - p.xc1, p.yw1 - p.yc1); p["win"] = (p.sep >= SEP_WIN).astype(float)
duel = p.merge(W[["nfl_id", "burst_z", "display_name"]].rename(columns={"nfl_id": "wr", "display_name": "wname", "burst_z": "wr_burst_z"}), on="wr")
duel = duel.merge(C[["nfl_id", "burst_z", "brk_z", "display_name"]].rename(columns={"nfl_id": "cb", "display_name": "cname", "burst_z": "cb_burst_z", "brk_z": "cb_brk_z"}), on="cb")
n_all = len(duel)
duel_b = duel[duel.wr_burst_z.notna() & duel.cb_brk_z.notna()].copy()
duel = duel[duel.wr_burst_z.notna() & duel.cb_burst_z.notna()].reset_index(drop=True)
duel["trait_diff"] = duel.wr_burst_z - duel.cb_burst_z
duel["trait_diff_z"] = (duel.trait_diff - duel.trait_diff.mean()) / duel.trait_diff.std()
duel.drop(columns=["xw0", "yw0", "xc0", "yc0", "xw1", "yw1", "xc1", "yc1"]).to_parquet(f"{O}/coverage_pairs.parquet", index=False)
mark(f"duels {len(duel)} (tracked {n_tracked}, aligned {n_aligned}, thrown {n_thrown}, traits missing {n_all - len(duel)})")

# ------------------------------------------------------------------ penalised logistic
TOP_ROUTES = duel.route_ran.value_counts(); TOP_ROUTES = [r for r, c in TOP_ROUTES.items() if c >= 80][1:]
def design(df, tcol="trait_diff_z"):
    F = pd.DataFrame({"icpt": 1.0}, index=df.index)
    if tcol: F[tcol] = df[tcol]
    for k in (2, 3, 4): F[f"down{k}"] = (df.down == k).astype(float)
    yb = pd.cut(df.yards_to_go, [0, 3, 6, 10, 99], labels=False)
    for k in (1, 2, 3): F[f"ytg{k}"] = (yb == k).astype(float)
    F["press"] = (df.dx0 < 3).astype(float); F["off7"] = (df.dx0 >= 7).astype(float)
    F["tt"] = df.tt.clip(1, 5) - 2.7
    for r in TOP_ROUTES: F[f"r_{r}"] = (df.route_ran == r).astype(float)
    return F
def rand_block(df, RU, BU, GU):
    n = len(df); ri = np.searchsorted(RU, df.wr); bi = np.searchsorted(BU, df.cb); gi = np.searchsorted(GU, df.game_id)
    rows = np.repeat(np.arange(n), 3); cols = np.column_stack([ri, len(RU) + bi, len(RU) + len(BU) + gi]).ravel()
    return sp.csr_matrix((np.tile([1.0, -1.0, 1.0], n), (rows, cols)), shape=(n, len(RU) + len(BU) + len(GU)))
def fit(Xf, Z, y, wts, lam, x0=None):
    nf = Xf.shape[1]; X = sp.hstack([sp.csr_matrix(Xf), Z]).tocsr(); pen = np.r_[np.zeros(nf), np.full(Z.shape[1], lam)]
    def f(b):
        eta = X @ b; pp_ = expit(eta)
        return (wts * (np.logaddexp(0, eta) - y * eta)).sum() + 0.5 * (pen * b * b).sum(), X.T @ (wts * (pp_ - y)) + pen * b
    return minimize(f, np.zeros(X.shape[1]) if x0 is None else x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x
def predict(b, Xf, Z): return expit(sp.hstack([sp.csr_matrix(Xf), Z]).tocsr() @ b)
def ll(y, q): q = np.clip(q, 1e-9, 1 - 1e-9); return -(y * np.log(q) + (1 - y) * np.log(1 - q))

RU = np.sort(duel.wr.unique()); BU = np.sort(duel.cb.unique()); GU = np.sort(duel.game_id.unique())
y = duel.win.to_numpy(); XF = design(duel); FN = list(XF.columns); Xf = XF.to_numpy(); Z = rand_block(duel, RU, BU, GU); ones = np.ones(len(y))
gfold = pd.Series(rng.permutation(len(GU)) % 5, index=GU); fold = duel.game_id.map(gfold).to_numpy()
cv = {}
for lam in (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0):
    L = 0.0
    for k in range(5):
        tr, te = fold != k, fold == k
        L += ll(y[te], predict(fit(Xf[tr], Z[tr], y[tr], ones[tr], lam), Xf[te], Z[te])).sum()
    cv[lam] = L / len(y)
LAM = min(cv, key=cv.get); print("ridge CV", cv, "->", LAM, flush=True)
b_hat = fit(Xf, Z, y, ones, LAM); ji = FN.index("trait_diff_z"); coef = float(b_hat[ji])
mark("fit")
ri = np.searchsorted(RU, duel.wr); bi = np.searchsorted(BU, duel.cb)
def twoway():
    cr = np.bincount(rng.integers(0, len(RU), len(RU)), minlength=len(RU)); cb_ = np.bincount(rng.integers(0, len(BU), len(BU)), minlength=len(BU))
    return (cr[ri] * cb_[bi]).astype(float)
boot = []
for _ in range(NB):
    wb = twoway(); m = wb > 0
    boot.append(fit(Xf[m], Z[m], y[m], wb[m], LAM, x0=b_hat)[ji])
boot = np.array(boot); ci = np.percentile(boot, [2.5, 97.5]).tolist()
mark("bootstrap")
rtr = duel.drop_duplicates("wr").set_index("wr").wr_burst_z; btr = duel.drop_duplicates("cb").set_index("cb").cb_burst_z
null = []
for _ in range(NN):
    rp = pd.Series(rng.permutation(rtr.to_numpy()), index=rtr.index); bp = pd.Series(rng.permutation(btr.to_numpy()), index=btr.index)
    td = duel.wr.map(rp).to_numpy() - duel.cb.map(bp).to_numpy(); td = (td - td.mean()) / td.std()
    Xn = Xf.copy(); Xn[:, ji] = td; null.append(fit(Xn, Z, y, ones, LAM, x0=b_hat)[ji])
null = np.array(null); null_share = float(np.mean(np.abs(null) >= abs(coef))); nlo, nhi = np.percentile(null, [2.5, 97.5])
mark("null")
Xs = np.column_stack([np.delete(Xf, ji, axis=1), duel.wr_burst_z.to_numpy(), duel.cb_burst_z.to_numpy()])
bs = fit(Xs, Z, y, ones, LAM); sep_terms = {"wr_burst_z": float(bs[Xs.shape[1] - 2]), "cb_burst_z": float(bs[Xs.shape[1] - 1])}
# secondary trait: corner break speed (same model on its own complete-trait subset, bootstrap 300)
sec = {"n": int(len(duel_b))}
if len(duel_b) > 200:
    db = duel_b.reset_index(drop=True); db["tdb"] = db.wr_burst_z - db.cb_brk_z; db["tdb"] = (db.tdb - db.tdb.mean()) / db.tdb.std()
    RU_b, BU_b, GU_b = np.sort(db.wr.unique()), np.sort(db.cb.unique()), np.sort(db.game_id.unique())
    Xb = design(db, "tdb").to_numpy(); Zb = rand_block(db, RU_b, BU_b, GU_b); yb_ = db.win.to_numpy(); ob = np.ones(len(yb_))
    bb = fit(Xb, Zb, yb_, ob, LAM); rib = np.searchsorted(RU_b, db.wr); bib = np.searchsorted(BU_b, db.cb); sb = []
    for _ in range(min(NB, 300)):
        cr = np.bincount(rng.integers(0, len(RU_b), len(RU_b)), minlength=len(RU_b)); cc = np.bincount(rng.integers(0, len(BU_b), len(BU_b)), minlength=len(BU_b))
        wb = (cr[rib] * cc[bib]).astype(float); m = wb > 0; sb.append(fit(Xb[m], Zb[m], yb_[m], wb[m], LAM, x0=bb)[1])
    sec.update({"coef": float(bb[1]), "or": float(np.exp(bb[1])), "ci95": np.percentile(sb, [2.5, 97.5]).tolist(), "n_wr": int(len(RU_b)), "n_cb": int(len(BU_b))})
# secondary outcome: separation in yards, OLS slope on trait_diff_z, two-way bootstrap
A = np.column_stack([ones, duel.trait_diff_z.to_numpy()]); sepv = duel.sep.to_numpy()
gslope = float(np.linalg.lstsq(A, sepv, rcond=None)[0][1]); gb = []
for _ in range(min(NB, 500)):
    sw = np.sqrt(twoway()); gb.append(np.linalg.lstsq(A * sw[:, None], sepv * sw, rcond=None)[0][1])
gci = np.percentile(gb, [2.5, 97.5]).tolist()
# targeted share by won/lost rep (football reading of the outcome)
tgt = duel.assign(t=duel.target.astype(float)).groupby("win").t.mean().to_dict()

# ------------------------------------------------------------------ weekly replay, 2025 weeks 2-18
Xi = np.delete(Xf, ji, axis=1); rep = []; sheet = None
wk_counts = duel[duel.season == 2025].groupby("week").size()
sheet_week = int(wk_counts.loc[2:18].idxmax()) if len(wk_counts.loc[2:18]) else None
for wk in range(2, 19):
    te = ((duel.season == 2025) & (duel.week == wk)).to_numpy()
    if te.sum() == 0: continue
    tr = ((duel.season < 2025) | ((duel.season == 2025) & (duel.week < wk))).to_numpy()
    bt_ = fit(Xf[tr], Z[tr], y[tr], ones[tr], LAM); bi_ = fit(Xi[tr], Z[tr], y[tr], ones[tr], LAM)
    pt = predict(bt_, Xf[te], Z[te]); pi = predict(bi_, Xi[te], Z[te])
    rep.append(pd.DataFrame({"week": wk, "wr": duel.wr[te].to_numpy(), "cb": duel.cb[te].to_numpy(), "y": y[te], "ll_t": ll(y[te], pt), "ll_i": ll(y[te], pi)}))
    if wk == sheet_week:
        X = sp.hstack([sp.csr_matrix(Xf[tr]), Z[tr]]).tocsr(); q = expit(X @ bt_)
        pen = np.r_[np.zeros(Xf.shape[1]), np.full(Z.shape[1], LAM)]
        Cv = np.linalg.inv((X.T @ sp.diags(q * (1 - q)) @ X).toarray() + np.diag(pen + 1e-8))
        sub = duel[te].copy(); sub["p"] = pt; Xt = sp.hstack([sp.csr_matrix(Xf[te]), Z[te]]).tocsr().toarray()
        sub["se"] = np.sqrt(np.einsum("ij,jk,ik->i", Xt, Cv, Xt)); sub["eta"] = np.log(sub.p / (1 - sub.p))
        sheet = sub.groupby(["wr", "cb", "wname", "cname"]).agg(reps=("win", "size"), won=("win", "mean"), eta=("eta", "mean"), se=("se", "mean")).reset_index()
        sheet["p"] = expit(sheet.eta); sheet["lo"] = expit(sheet.eta - 1.96 * sheet.se); sheet["hi"] = expit(sheet.eta + 1.96 * sheet.se)
rep = pd.concat(rep, ignore_index=True); rep["d"] = rep.ll_t - rep.ll_i
R2, B2 = np.unique(rep.wr), np.unique(rep.cb); r2 = np.searchsorted(R2, rep.wr); b2 = np.searchsorted(B2, rep.cb); dboot = []
for _ in range(1000):
    cr = np.bincount(rng.integers(0, len(R2), len(R2)), minlength=len(R2)); cc = np.bincount(rng.integers(0, len(B2), len(B2)), minlength=len(B2))
    wb = (cr[r2] * cc[b2]).astype(float); dboot.append((wb * rep.d).sum() / max(wb.sum(), 1))
dci = np.percentile(dboot, [2.5, 97.5]).tolist(); dmean = float(rep.d.mean())
mark("replay")

# ------------------------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(19.5, 7.4), dpi=100, gridspec_kw={"width_ratios": [1, 1, 1.5]})
a = ax[0]
a.axvspan(np.exp(nlo), np.exp(nhi), color="#cccccc", alpha=.7, label=f"shuffled-trait null, 95% ({NN} shuffles)")
a.errorbar([np.exp(coef)], [3], xerr=[[np.exp(coef) - np.exp(ci[0])], [np.exp(ci[1]) - np.exp(coef)]], fmt="o", color="#1f4e79", ms=9, capsize=5,
           label=f"duel model, 95% two-way bootstrap ({NB})")
a.plot([np.exp(sep_terms["wr_burst_z"])], [2], "s", color="#b85c00", ms=8, label="receiver burst alone")
a.plot([np.exp(-sep_terms["cb_burst_z"])], [1], "D", color="#2e7d32", ms=8, label="corner burst alone, sign flipped")
if "coef" in sec:
    a.errorbar([sec["or"]], [0], xerr=[[sec["or"] - np.exp(sec["ci95"][0])], [np.exp(sec["ci95"][1]) - sec["or"]]], fmt="^", color="#6a1b9a", ms=8, capsize=4,
               label=f"receiver burst - corner break speed (n {sec['n']:,})")
a.axvline(1, color="k", lw=.8); a.set_yticks([0, 1, 2, 3])
a.set_yticklabels(["burst - corner\nbreak (per SD)", "corner burst\n(per SD slower)", "receiver burst\n(per SD)", "burst difference\n(per SD)"])
a.set_xlabel("odds ratio that the rookie receiver is open (>= 2 yd) at the throw"); a.set_ylim(-.7, 4.6); a.legend(fontsize=7.5, loc="upper left")
a.set_title(f"{len(duel):,} man-coverage reps, {len(RU)} receivers x {len(BU)} corners", fontsize=10)
b = ax[1]
q = pd.qcut(duel.trait_diff_z, 3, labels=["corner faster", "even", "receiver faster"])
for lab, col in zip(q.cat.categories, ["#2e7d32", "#888888", "#b85c00"]):
    s = np.sort(duel.sep[q == lab].to_numpy()); b.plot(s, 1 - np.arange(len(s)) / len(s), color=col, lw=2, label=f"{lab} (n {len(s):,}, open {np.mean(s >= SEP_WIN):.2f})")
b.axvline(SEP_WIN, color="k", ls=":", lw=1); b.set_xlim(0, 10); b.set_xlabel("receiver-corner distance at the throw (yd)")
b.set_ylabel("share of reps with at least this separation"); b.legend(fontsize=8); b.set_title("Separation by Combine burst tercile (raw, no model)", fontsize=10)
c = ax[2]
if sheet is not None and len(sheet):
    s = sheet.sort_values(["reps", "p"], ascending=[False, False]).head(20).sort_values("p", kind="stable").reset_index(drop=True); yv = np.arange(len(s))
    c.hlines(yv, s.lo, s.hi, color="#1f4e79", lw=2); c.plot(s.p, yv, "o", color="#1f4e79", label="forecast before kickoff, 95% interval")
    c.plot(s.won, yv, "x", color="#c62828", ms=8, label="share of reps open that week")
    c.set_yticks(yv); c.set_yticklabels([f"{r} vs {k}  ({n})" for r, k, n in zip(s.wname, s.cname, s.reps)], fontsize=8)
    c.axvline(float(y.mean()), color="grey", ls=":", lw=1, label=f"all reps, open rate {y.mean():.2f}"); c.set_xlim(0, 1)
    c.set_xlabel("P(rookie receiver open >= 2 yd from the rookie corner at the throw)"); c.legend(fontsize=8, loc="lower right")
    c.set_title(f"Coverage duel sheet, 2025 week {sheet_week}: forecasts from earlier weeks only", fontsize=10)
fig.suptitle(f"Coverage Duel: rookie receiver vs the rookie corner in man on him; held-out log loss, traits minus identities "
             f"{dmean*1e3:+.2f} [{dci[0]*1e3:+.2f}, {dci[1]*1e3:+.2f}] x1e-3 (2025 wk 2-18)", fontsize=11.5)
fig.tight_layout(); fig.savefig(f"{O}/coverage_duel.png"); plt.close(fig)
if sheet is not None: sheet.to_csv(f"{O}/coverage_sheet_week.csv", index=False)

out = {"idea": "R2 Coverage Duel", "n_man_coplay_pairs": n_pairs, "n_pairs_tracked_at_snap": int(n_tracked), "n_aligned_matched": int(n_aligned),
       "n_thrown": int(n_thrown), "n_traits_missing_excluded": int(n_all - len(duel)), "n_duels": int(len(duel)),
       "n_duels_by_season": {str(k): int(v) for k, v in duel.groupby("season").size().items()}, "n_receivers": int(len(RU)), "n_corners": int(len(BU)),
       "n_games": int(len(GU)), "open_rate": float(y.mean()), "sep_median_yd": float(np.median(duel.sep)), "trait_n_players": trait_n,
       "matching": {"assignment": "MAN", "dy_max_yd": DY_MAX, "dx_max_yd": DX_MAX, "win_sep_yd": SEP_WIN, "at": "snap (match), pass_forward (outcome)"},
       "routes_as_fixed": TOP_ROUTES, "ridge_cv_logloss": {str(k): v for k, v in cv.items()}, "ridge_lambda": LAM,
       "fixed_effects": dict(zip(FN, map(float, b_hat[:len(FN)]))), "trait_diff_coef": coef, "trait_diff_ci95": ci, "trait_diff_or": float(np.exp(coef)),
       "n_boot": NB, "null_q025_q975": [float(nlo), float(nhi)], "null_share_abs_ge": null_share, "n_null": NN, "unconstrained": sep_terms,
       "secondary_trait_cb_break": sec, "sep_slope_yd_per_sd": gslope, "sep_slope_ci95": gci, "target_rate_by_win": {str(k): float(v) for k, v in tgt.items()},
       "replay": {"weeks": "2025 wk 2-18 expanding", "n": int(len(rep)), "logloss_traits_minus_identity": dmean, "ci95": dci,
                  "logloss_traits": float(rep.ll_t.mean()), "logloss_identity": float(rep.ll_i.mean())},
       "sheet_week": sheet_week, "sheet_rows": 0 if sheet is None else int(len(sheet)),
       "falsifier_fired": bool(not (ci[0] > 0) or not (dci[1] < 0)),
       "stage_s": stage, "wall_s": round(time.time() - T0, 1), "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}
json.dump(out, open(f"{O}/coverage_duel.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ("n_duels", "n_receivers", "n_corners", "open_rate", "trait_diff_coef", "trait_diff_ci95", "null_share_abs_ge",
                                      "secondary_trait_cb_break", "sep_slope_yd_per_sd", "sep_slope_ci95", "replay", "falsifier_fired", "wall_s", "peak_rss_gb")}, default=float))
