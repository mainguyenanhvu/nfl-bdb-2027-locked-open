# Locked Open: What the Combine Knows About the Last Half Second of a Route

Code for the Big Data Bowl 2027 Writeup in `WRITEUP.md`. It forecasts, from Combine tracking and two in-game velocities, whether a receiver will be open at the throw.

## Reproduce

1. Download the competition files from https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data. This repository holds no competition data.
2. Use Python 3.12 and run `pip install -r requirements.txt`.
3. Run

```
sh reproduce.sh <competition csv folder> <empty work folder>
```

The last line must be `GATE PASS []`. The numbers are then in `out/` and the figures in `figures/`. Only the competition files are read.

The Kaggle notebook https://www.kaggle.com/code/mainguyenanhvu/nfl-bdb-2027-locked-open runs the same scripts on the competition files.

## Files

| file | what it does |
|---|---|
| `reproduce.sh` | runs all steps below, in order |
| `prepare_data.py` | converts the csv files to parquet |
| `coverage_duel.py` | builds the table of paired reps: receiver, corner, play |
| `run.sh` | runs the seven scripts below from the parquet folder and the table of paired reps |
| `engine.py` | movement limits from the Combine drills; state of both players before the throw |
| `forecast.py` | clouds of drill movement, the call, and the comparisons with other forecasts |
| `couple.py` | how much of the receiver's movement the corner copies |
| `robust.py` | the half-second result under other definitions |
| `use.py` | targets by call; choice of the displayed rep |
| `display.py` | Figures 1 to 4 |
| `gate.py` | compares the numbers of `WRITEUP.md` with `out/` and exits with an error on a mismatch |
| `RULE.txt`, `RULE2.txt`, `RULE3.txt` | test rules and their two amendments |

`RULE.txt` names an earlier exploratory file, `horizon_fair.json`. No script reads it, and it is not included.

## Licence

The code is under the MIT licence (`LICENSE`). The competition data have their own licence and may not be redistributed here. `out/` holds tables derived from them, so `.gitignore` excludes it.
