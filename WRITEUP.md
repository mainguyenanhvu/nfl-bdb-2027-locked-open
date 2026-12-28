# Locked Open: What the Combine Knows About the Last Half Second of a Route

## 1. One rep, two answers

Denver against the Chargers, 2025 week 18, 3rd and 5. Troy Franklin runs a corner route against Cam Hart. Half a second before the ball leaves, they are 1.4 yards apart. On a still frame Franklin is covered.

He is not. Franklin is at speed and Hart has just started to turn. We projected both players and added the range of movement that Combine drills show at those speeds. Franklin was open in 99% of the draws. At the throw he was 3.6 yards clear. The ball went to another receiver and fell incomplete.

![Figure 1](figures/rep.gif)

*Figure 1. Franklin (blue) and Hart (orange). The clouds show where each player can be at the throw. A written rule picked this rep before we looked at its result: the largest disagreement with the still frame.*

**Half a second before the throw, most routes are already decided, and Combine tracking alone can say which.** On 1,160 rookie-contract man-coverage reps:

- The Combine forecast calls **73%** of reps "locked open" or "locked covered". **All 843 calls were right.**
- Quarterbacks still threw to **73** receivers who were locked covered. They completed 34%, against 73% to receivers who were locked open.
- Earlier than about 0.7 seconds the forecast breaks down, for one reason: corners copy receivers, and no Combine drill puts two players on the field.

## 2. How a rep is locked

**The reps.** A drafted receiver runs a route against a drafted corner assigned to him in man coverage (classes of 2023-2025, regular season). *Open* means at least 2 yards apart when the ball leaves the hand. That happens on 40% of reps.

**Step 1: momentum.** Take each player's position and velocity half a second before the throw. Assume that neither changes. This gives a *projected gap*.

**Step 2: what the body can change.** Nobody runs in a straight line for ever. The Combine drills show how far a player can depart from his own momentum in half a second. We cut every position drill (106 receivers, 60 corners) into half-second windows and measured that departure in yards, forward, backward and sideways. The result is a cloud around each projected spot. The cloud uses only drill frames run at a similar speed, by classes drafted up to that season.

**Step 3: the call.** Draw 2,000 pairs of end points. If at least 90% are open, the rep is **locked open**. If at most 10% are, it is **locked covered**. Everything else is **live**.

No NFL frame trains this forecast. It takes two velocities from the game and all its knowledge of movement from Indianapolis.

## 3. The half-second call holds

![Figure 2](figures/lock.png)

*Figure 2. Left: projected gap against the real gap at the throw; reps beyond 10 yards are not drawn. Right: the projected gap at which a rep locks, by time.*

| still frame, 0.5 s before the throw | locked open | live | locked covered |
|---|---|---|---|
| 2 yards or more apart (490 reps) | 362, all open | 111, 42 open | 17, **none open** |
| closer than 2 yards (670 reps) | 18, **all open** | 209, 40 open | 443, none open |

*Table 1. The 35 reps in bold are locked the other way from what the still frame shows.*

**Against the still frame.** A model that reads the yards between the players, fitted on NFL reps, makes 796 calls at the same 90% confidence and gets 22 wrong. Its forecast error (log loss) is 0.264. The Combine forecast scores 0.127, a difference of -0.137 [-0.164, -0.109].

**What it is worth in film.** A model fitted on the projected gap needs about 80 labelled NFL reps to match the Combine forecast. With all the reps it does better (0.084). Clouds cut from NFL games instead of drills do no better than the Combine clouds (-0.002 [-0.008, +0.004] in favour of the Combine).

**We tried to break it.**

- *Smoothed tracking.* The supplied speed may borrow from later frames. With velocity rebuilt from past positions only, 632 reps lock and none is wrong.
- *Other definitions of open.* At 2.5 yards, 952 calls and none wrong. At 1.5 yards, 622 calls and 3 wrong. At 3 yards, 1,031 calls and 1 wrong.
- *Seasons.* No wrong call in 2023, 2024 or 2025.
- *Random draws.* Six random seeds gave 838 to 843 calls and none wrong.

## 4. Where the Combine stops: the corner copies

![Figure 3](figures/clock.png)

*Figure 3. Forecast error by time before the throw.*

We had set the main test at one second before the throw, and there the Combine forecast **failed**: 0.683 against 0.417 for yards. The half-second result was a secondary test. The failure is the more useful finding.

Clouds cut from NFL games failed at one second too (0.601). So the main fault is not in the drills. It is in moving each player alone. When a receiver breaks, his corner breaks with him.

![Figure 4](figures/copy.png)

*Figure 4. Left: share of the receiver's departure from momentum that the corner matches, with 95% intervals; the grey bars use a different receiver on the same route. Right: the same share by corner.*

In the last second a corner copies **72%** of his receiver's movement [68, 77], measured as departure from momentum. Some of that is choreography, since both run the same kind of play: matched with a stranger on the same route, the share is 25%. The rest is coverage.

Adding copying to the Combine clouds (the copied share, a small closing term and a narrower cloud for the corner, all fitted on other games) cuts the one-second error from 0.683 to 0.362. That now beats yards by 0.055 [0.007, 0.103]. At 1.5 seconds and earlier, yards are still better.

**Who copies best?** Deonte Banks (88%), Quinyon Mitchell (86%) and Riley Moss (82% on 123 reps) lead. Josh Newton (49%) and Jarrian Jones (45%) trail. The ranking has some stability (0.64 between odd and even weeks, 18 corners), but no corner is clearly apart from the group once small samples are allowed for. No Combine measure we tested predicts it: the closest, the 10-yard split, has a rank correlation of -0.44 (p = 0.07, one of eight tried).

## 5. What a staff does with it

**On Monday: grade the decision, not the picture.** For each target, stop the film half a second before release.

| call at 0.5 s | targets | completed | EPA per target | intercepted | average depth |
|---|---|---|---|---|---|
| Locked open | 106 | 73% | +0.54 | 2 | 10.0 yd |
| Live | 73 | 47% | +0.31 | 0 | 14.2 yd |
| Locked covered | 73 | 34% | -0.39 | 4 | 18.2 yd |

*Table 2. Targets by call. Exploratory: this table was not part of the written test plan.*

Locked-covered throws were deeper. At equal depth the gap in completion is still 30 points [17, 42]. More than one target in four went to a receiver whose corner could no longer be shaken off. That is a note for the quarterback's read, not for the receiver's grade.

**On the practice field: coach the margin.** Half a second before the ball comes out, a receiver needs a projected gap of **2.6 yards** to be locked open. Below **1.3** he is locked covered (Figure 2, right). The projected gap counts velocity as well as space. A club with practice tracking can check it on Thursday.

**In the defensive room: track the copied share.** It says how much of a receiver's break the corner answers. Treat a one-season number as a prompt for film study.

**At the Combine: put two players in one drill.** Drills run alone describe the last half second. They cannot describe the second before it. A mirrored drill, one receiver breaking and one corner reacting, would measure the copied share before the draft. In our data the link between the two players nearly halves the forecast error at one second.

## 6. Limits

- **A grading tool, not a trigger.** The clock runs back from the throw, so the call grades film. It does not tell a quarterback when to throw.
- **The ball is in the air afterwards.** We measure space at release, not at the catch. Tracking has no ball and no quarterback, so throwing lanes and safety help are unseen. That is why an open receiver who was not targeted is not automatically a mistake.
- **The clouds are too wide.** They hold 72% of reps inside their 50% range, so the forecast calls some reps live that were settled.
- **The player's own drills add nothing here.** Replacing the position cloud by each man's own cloud changes the half-second error by -0.001 [-0.004, +0.003]. The Combine describes what the position can do.
- **An idea we dropped.** We first turned Combine speed and turning limits into a receiver's "head start" in seconds. One second out it explained 74% of the variation in separation. Plain constant velocity explained 94%.
- **Drafted players only.** Veterans have no Combine tracking in the data. Intervals account for repeated receivers, corners and games.

## Appendix: data and code

Data: Big Data Bowl 2027 files only. Test rules and both amendments, dated before each run, are in `RULE.txt`, `RULE2.txt` and `RULE3.txt`. From the table of paired reps, `run.sh` rebuilds every number and figure on a CPU in about three minutes. Public notebook: https://www.kaggle.com/code/mainguyenanhvu/nfl-bdb-2027-locked-open. Repository, MIT licence: https://github.com/mainguyenanhvu/nfl-bdb-2027-locked-open.

Drawing where a player could have been, instead of only where he was, follows the 2026 Big Data Bowl finalists.
