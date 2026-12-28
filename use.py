"""What a staff reads from the half-second call. usage: use.py <Big Data Bowl 2027 parquet folder> <pair table parquet>; writes out/use.json, out/shown.json"""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
import engine as E

A = pd.read_parquet(E.O / "forecast.parquet"); R = {}
pp = pd.read_parquet(E.D / "player_play.parquet", columns=E.K + ["nfl_id", "pass_result", "expected_points_added", "target", "rec_yards", "play_nullified_by_penalty", "pass_length"]).rename(columns={"nfl_id": "wr", "target": "tgt"})
z = A[A.h == .5].merge(pp, on=E.K + ["wr"], how="left").reset_index(drop=True); z["call"] = np.select([z.p_combine >= .9, z.p_combine <= .1], ["locked open", "locked covered"], "live"); z["still"] = np.where(z.yards >= 2, "far", "near")
t = z[z.tgt.fillna(False).astype(bool) & (z.play_nullified_by_penalty != "Y")].reset_index(drop=True); t["comp"] = (t.pass_result == "C").astype(float); print(t.pass_result.value_counts().to_dict())
g = lambda q: dict(n=len(q), completion=float(q.comp.mean()), epa=float(q.expected_points_added.mean()), intercepted=int((q.pass_result == "IN").sum()), air=float(q.pass_length.mean()))
R["targets"] = {k: g(q) for k, q in t.groupby("call")}; R["targets_still"] = {k: g(q) for k, q in t.groupby("still")}; R["targets_n"] = len(t)
o, c = (t.call == "locked open").to_numpy(), (t.call == "locked covered").to_numpy()
for nm, col in (("comp", "comp"), ("epa", "expected_points_added")): v = t[col].to_numpy(float); R["open_minus_covered_" + nm] = E.jack(t, E.UNITS, lambda m: v[m & o].mean() - v[m & c].mean())
X = np.column_stack([o, c, t.pass_length.fillna(t.pass_length.median())]).astype(float)
for nm, col in (("comp", "comp"), ("epa", "expected_points_added")): v = t[col].to_numpy(float); R["open_minus_covered_same_depth_" + nm] = E.jack(t, E.UNITS, lambda m: float(np.subtract(*E.ols(X[m], v[m])[1:3])))
fa = (t.still == "far").to_numpy(); v = t.comp.to_numpy(); R["far_minus_near_comp"] = E.jack(t, E.UNITS, lambda m: v[m & fa].mean() - v[m & ~fa].mean()); R["targets_missing_air"] = int(t.pass_length.isna().sum())
R["calls"] = {k: dict(n=len(q), targeted=int(q.tgt.fillna(False).astype(bool).sum())) for k, q in z.groupby("call")}
R["margin"] = {}
for h in (.1, .2, .3, .4, .5, .6, .7):
    q = A[A.h == h]; s = np.linspace(0, 12, 2401); i = IsotonicRegression(out_of_bounds="clip").fit(q.proj, q.p_combine).predict(s); R["margin"][str(h)] = dict(open=float(s[(i >= .9).argmax()]), covered=float(s[max((i > .1).argmax() - 1, 0)]) if i[0] <= .1 else None)
w = z.groupby("wr").agg(name=("wname", "first"), n=("wr", "size"), locked_open=("call", lambda s: (s == "locked open").mean()), locked_cov=("call", lambda s: (s == "locked covered").mean()), openrate=("win", "mean")); w = w[w.n >= 25].sort_values("locked_open", kind="stable", ascending=False); print(w.round(3).to_string()); w.round(3).to_csv(E.O / "receivers.csv")
q = A[(A.h == .5) & (A.season == 2025) & A.week.between(10, 18) & (A.tt >= 2) & (A.yards < 2)].assign(gap=lambda d: d.p_combine - d.p_yards).sort_values(["gap", "game_id", "play_id"], ascending=[False, True, True]); s = q.iloc[0]; n = pd.read_parquet(E.D / "player_play.parquet", columns=E.K + ["nfl_id", "play_description", "team_abbr", "quarter", "pass_result"]); n = n[(n.game_id == s.game_id) & (n.play_id == s.play_id)]
gm = pd.read_parquet(E.D / "games.parquet").set_index("game_id").loc[s.game_id]
sh = {k: (v.item() if hasattr(v, "item") else v) for k, v in s[["game_id", "play_id", "wr", "cb", "wname", "cname", "week", "down", "yards_to_go", "route_ran", "tt", "target", "yards", "proj", "p_combine", "p_yards", "sep", "gap"]].items()}
sh.update(home=gm.home_team_abbr, away=gm.visitor_team_abbr, wr_team=n[n.nfl_id == s.wr].team_abbr.iloc[0], cb_team=n[n.nfl_id == s.cb].team_abbr.iloc[0], quarter=int(n.quarter.iloc[0]), result=n.pass_result.iloc[0], description=n.play_description.iloc[0], candidates=len(q)); E.save("shown.json", sh); E.save("use.json", R)
print(q[["wname", "cname", "week", "route_ran", "yards", "proj", "p_combine", "p_yards"]].head(4).to_string())
