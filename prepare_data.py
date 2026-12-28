"""Convert the competition csv files to parquet, one file per csv, same stem.
usage: prepare_data.py <competition csv folder> <parquet folder>"""
import sys
from pathlib import Path
import pandas as pd

src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
for stem in ("players", "games", "player_play", "combine_results", "combine_tracking", "game_tracking_2023", "game_tracking_2024", "game_tracking_2025"):
    d = pd.read_csv(src / f"{stem}.csv", low_memory=False); d.to_parquet(dst / f"{stem}.parquet", index=False); print(stem, d.shape, flush=True); del d
