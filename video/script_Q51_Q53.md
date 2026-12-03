# Video script: Question 5.1 (guidance and hazard avoidance) and Question 5.3 (ablation and failure analysis)

**Time budget:** about 3 min 30 s (5.1 about 2 min, 5.3 about 1 min 30 s). Sentences marked *(optional)* can be dropped if the team is short on time.
**On screen:** report page 6 (5.1: formulation, then Table "Status of the guidance constraints"), then page 8 (5.3: ablation table, then the failure figure S05, seed 104).
**Rule from the assignment:** "Explain your work in your own words; do not read from a script." Read the text once or twice, then talk from the **key points** boxes.
**Numbers:** taken from the final report PDF (Table 5, per-scenario ablation). Q5 is on pages 6 to 8 of the report.

---

## Part 1: Question 5.1, guidance formulation and hazard avoidance (about 2 min)

> *[Show the top of page 6: free space and the guidance problem.]*

**Say:**

"Question 5.1 extends our Phase 1 SOCP with the wind and the obstacles.

First, the obstacles. Rocks, no-fly zones and the terrain are convex polygons. We inflate each one by a 1.15 meter box that contains the lander, so only its centre has to avoid them. We cut the remaining free space vertically into trapezoids, and chains of trapezoids give a few overlapping convex regions, each one a set of linear inequalities. A path is a sequence of regions from the start to the approach gate.

The SOCP keeps the Phase 1 variables: u, sigma and the log-mass z, with 20 intervals. The terminal condition is the approach gate above the pad. The wind enters the dynamics: the steady wind plus the shear, evaluated at the node altitude, plus the expected gust drift from 5.2. On each interval, both end positions must lie in the region assigned to that interval.

> *[Show the constraint table.]*

Now the classification. Initial state, gate and mass bounds are natively linear. The thrust cone and the tilt limit are losslessly convexified, and we check it numerically with the relaxation gap. The thrust bounds use the conservative Taylor bounds of Question 1, with 90% of the maximum thrust. The region constraints are conservative at the nodes; between nodes the arc can cut a corner by about delta t squared times a over 8. The wind model is an approximation, neither conservative nor optimistic. Two things are not conservative: the slack fallback when the wind pushes us out of a region, and in low gravity the relaxation of the thrust set to zero to rho 2, which is not lossless.

Finally, choosing the regions is combinatorial. Instead of a mixed-integer program, we rank paths by the length of their shortest polyline, and for the two best we search the switching nodes and the flight time. Every SOCP is solved to global optimality, but this outer search is a heuristic. *(optional)* Every 0.5 seconds we replan on the same path, and only search again if that fails."

**Key points (look at these, not at the text):**
- Free space: inflate polygons by the box (1.15 m) → vertical cuts into trapezoids → overlapping convex regions A r ≤ c. Path = sequence of regions. No glide slope: the terrain is an obstacle.
- SOCP: N = 20, variables u, σ, z = ln m, gate |x_N| ≤ 0.5, y_N = y_g, v_N = (0, −v_g). Wind: w̄ + (s/10)(y_k + ℓ) + expected gust drift (5.2). Both ends of each interval in its region.
- Objective: fuel + risk penalty (5.2) + slack penalty + small smoothing term.
- Classification (table):
  - Initial state, gate, map box, mass: native linear, exact.
  - ‖u‖ ≤ σ, tilt 25°: lossless, certified if relative gap ≤ 1e-3.
  - Thrust bounds: Taylor (Q1.3) + 0.9 ρ2: conservative.
  - Regions with ν = 0: conservative on chords; arc error ≈ Δt²‖a‖/8.
  - Wind model (shear frozen at y_k, mean gust): approximation, neither.
  - Narrow regions (< 2 m): tilt ≤ 10°, conservative restriction.
  - NOT conservative: slack ν > 0 (fallback), low gravity [0, ρ2] (not lossless, sigma-delta pulses).
- Discrete choice: rank paths by shortest polyline (small SOCP), 2 best → grid + local refinement of switching nodes and t_g, then ×1.35 time margin. Replan every 0.5 s: ×1, 1.15, 1.3, switches ±2 nodes, then slack, then new search.

---

## Part 2: Question 5.3, leaderboard, ablation, failure analysis (about 1 min 30 s)

> *[Show the ablation table on page 8.]*

**Say:**

"On the public leaderboard we score 81.4.

For the ablation we flew 50 seeds per scenario, seeds 100 to 149, which we did not use for tuning. That is 500 episodes per variant, and we remove one component at a time. The full controller scores 80.9, with 2.2% hazards. Removing hazard avoidance is by far the worst: 29.6, and every episode of S04, S05, S06 and S10 hits a hazard. Removing the gust feedforward costs 7 points, mostly in S02, S03 and S05. Removing the wind from the plan costs only 2 points on average, because the feedforward then compensates the known wind; but in the narrow canyon of S05 it costs 10 points. And removing the risk penalty of 5.2 changes the score by plus 1.3, plus or minus 1.6, so within noise. Our safety comes from rejecting the wind, not from the risk margin.

> *[Show the failure figure.]*

The failure: the canyon, seed 104. The lander touches the left rock at the canyon entrance. After inflation, the centre has only 1.1 meters of room, and the plans pass within 0.3 meters of the inflated walls. At altitude the wind pushes the lander to the right, so it brakes at the 25 degree tilt limit and must rotate back in about one second. The planner assumes the thrust direction changes instantly, so the lander overshoots to the right and swings back to the left. Then, inside the canyon, the true wind drops below the model and the gust estimate lags, so it drifts further left. The tracking error reaches 0.2 meters, as large as the margin. A fix would be to tighten the corridor by the measured tracking error, or to put the gate higher above the canyon so that the rotation ends before entering it."

**Key points (look at these, not at the text):**
- Leaderboard: 81.4 (public, 10 seeds per scenario).
- Ablation: seeds 100–149, unseen during tuning, 10 scenarios × 50 = 500 episodes per variant.

| Variant | Score | Δ vs full | Hazard |
|---|---|---|---|---|
| Full | 80.9 | – | 2.2 % |
| No risk penalty (w_haz = 0) | 82.2 | +1.3 ± 1.6 | 1.6 % |
| No hazard avoidance | 29.6 | −51.3 ± 5.8 | 40.4 % |
| No gust feedforward | 73.6 | −7.3 ± 2.8 | 6.4 % |
| No wind in plan | 78.9 | −2.1 ± 2.1 | 4.0 % |

- Per scenario (Table 5): no avoidance → 100 % hazards in S04, S05, S06, S10; no feedforward → S02 (−30), S03 (−12), S05 (−15); no wind in plan → S05 (−10, hazards 12 → 20 %), S10 hazards 6 → 14 %; no risk penalty → S05 even better (75.0 vs 65.4).
- No wind in plan: the feedforward then cancels the whole known wind, so the average loss is small.
- Full controller: 97.0 % success, 2.6 ms per step (limit 50 ms).
- Risk penalty: within noise; its tube (2σ ≈ 0.25 m) is too optimistic.
- Failure S05, seed 104: room 1.1 m for the centre, plans 0.3 m from inflated walls.
  1. Wind ≈ 2 m/s² at altitude pushes right → braking at 25° tilt.
  2. Rotation back to −8° takes ≈ 1 s, the plan assumes it is instant → overshoot right, swing left.
  3. Wind drops in the canyon, gust estimate lags → drift left.
  - Tracking error 0.2 m ≈ margin. At contact the planning box is only 6 cm from the inflated rock.
- Fixes: hard tightening by the measured tracking error; higher gate above the canyon.

---

## Questions the engineer may ask (prepare short answers)

- **Is the relaxation still lossless with wind, regions and smoothing?** The theorem does not cover active region constraints or the smoothing term, so we certify numerically: relative gap ≤ 1e-3 during the search. Replans are not required to be certified; the feedback corrects the small error.
- **Why regions instead of SCP half-planes?** With a fixed path, the regions are fixed convex sets, so each plan is a single SOCP with no iterations. The price is the combinatorial choice of path, which we search heuristically.
- **Why not a mixed-integer program?** Binary variables for every node and region make the problem much harder to solve, and we replan every 0.5 s under a 50 ms per step budget. With few regions and only two candidate paths, our search only solves SOCPs.
- **Is the box conservative?** We inflate by 1.15 m in both directions, while the lander box is 1.0 m wide: 0.15 m of extra lateral margin. It still does not cover a strongly tilted lander, as the failure shows.
- **Why does the risk penalty not help?** Its spread is computed from a linear model of the tracking error and ignores the rotation delay, so it is too small (≈ 0.25 m at 2σ). The real errors come from the rotation and from wind changes, which Stage 1 of 5.2 handles.
- **Why a penalty and not chance constraints?** In a narrow corridor two opposing margins can overlap and make the SOCP infeasible; a penalty is always feasible.
- **Why seeds 100–149?** We tuned on other seeds, so these give an unbiased estimate. Differences of 1 to 2 points are within the 95 % interval; only avoidance and feedforward are clearly significant; the wind in the plan matters in the canyon (S05).
