# 4-2-3-1 on Paper, Man-to-Man on the Pitch

Code for the abstract *4-2-3-1 on Paper, Man-to-Man on the Pitch: What Formation Labels Do and Don't Tell*
(`abstract.md`): how much of a team's organization on the pitch its formation label describes, and how man-oriented
defending explains the rest. Bundesliga 2025/26, 306 matches.

> [!IMPORTANT]
> **The data are not public.** The analysis uses official tracking data of the Deutsche Fußball Liga (DFL), recorded
> with TRACAB, and the DFL's phases of play with formation labels. Licensing agreements with the DFL do not allow us
> to publish them, so this repository contains the code only and the results cannot be reproduced without access to
> the data.
>
> To try the code on real data, use the public DFL sample of seven matches (Bassek, Rein, Weber & Memmert 2025, *An
> integrated dataset of spatiotemporal and event data in elite soccer*, Scientific Data,
> [doi:10.1038/s41597-025-04505-y](https://doi.org/10.1038/s41597-025-04505-y); data on figshare,
> [doi:10.6084/m9.figshare.28196177](https://doi.org/10.6084/m9.figshare.28196177), CC BY 4.0). Its position files
> have the same format as ours and load with `scripts/convert_dfl_xml.py` (see [Data](#data)). It has no phases of
> play or formation labels, so the tracking functions in `formations/tracking.py` run on it, but the pipeline
> (`run_all.sh`) does not.

## Data

The two inputs are proprietary and not part of this repository (see above).

| Input | Setting | Content |
|---|---|---|
| Tracking data | `TRACKING_DATA_PATH` | DFL positional data, one `<MatchId>/tracking.parquet` per match (25 Hz; columns `section`, `team_id`, `person_id`, `frame_n`, `x`, `y`, `ball_possession`, `ball_status`, `timestamp`; the ball has `team_id` `BALL`) |
| Phases | `PHASES_FILE` | DFL phases of play with formation labels, one season: `MatchId`, `TeamId`, `PhaseId`, `Type` (`Spielaufbau` = build-up, `Mittelfeldpressing` = mid-block, `Abwehrpressing` = low block, `Angriffspressing` = high press), `StartFrame`, `EndFrame` (half-open), `formation` |

Shipped with the repository: `data/clubs.json` (DFL club ids and names) and `data/coach_changes.csv` (the season's
coach changes, from public sources).

The tracking parquet files are the DFL position XML files (`positions_raw_observed`), one row per frame and object,
with ball possession and status copied from the ball to every row of its frame. To convert XML files, such as the
public sample's `DFL_04_03_positions_raw_observed_*.xml`, into `TRACKING_DATA_PATH`:

```
python -m scripts.convert_dfl_xml path/to/DFL_04_03_positions_raw_observed_*.xml
```

Then `formations.tracking.load_match("DFL-MAT-J03WOH")`, `compute_orientation`, `match_phase_means` and
`match_streams` work on those matches. The last two need a phase table, and `match_streams` takes the ball possession
codes from out-of-possession phases.

Copy `.env.example` to `.env` and set the paths. Intermediate arrays go to `data/cache`, tables to
`results/tables`, figures to `results/figures` (all ignored by git).

## Running

Python 3.9+, `pip install -r requirements.txt`. Everything, in order (about 2.5 hours on 20 cores, most of it the HMM
fit and the distance matrices):

```
./run_all.sh
```

| Step | Script | Output |
|---|---|---|
| Out-of-possession phases cut at the first break of the block | `scripts/cut_breaks.py` | `data/cache/phases_cut.parquet`, `breaks.csv` |
| Phase mean positions, substitutions, match times and dates | `scripts/prepare.py` | `data/cache` |
| Label changes vs substitutions and half-time | `scripts/label_lineup.py` | `label_lineup.csv` |
| Out-of-fold label templates, distance of each phase to its label | `scripts/templates.py` | `template_scores.csv` |
| Baselines for the label templates: EFPI (Bekkers 2025) and chance | `scripts/efpi.py` | `template_baselines.csv` |
| EMD between all phases, noise-corrected nested decomposition | `scripts/decomposition.py` | `decomposition.csv` |
| Marking HMM: features, EM fit on the mid-block, scoring (also against placebo attackers) | `scripts/marking.py` | `marking_states.csv`, `marking_clubs.csv`, `marking_lines.csv` |
| Split-half reliability and placebos of the man-marking measure | `scripts/marking_checks.py` | `marking_reliability.csv`, `marking_placebo.csv` |
| Man-marking vs distance to the label and block instability; offset of the average shape vs spread | `scripts/instability.py` | `instability*.csv`, `clubs.csv` |
| Blind shape-break search and coach changes | `scripts/coach_changes.py` | `coach_blind_search.csv`, `coach_changes.csv` |
| Figures of the abstract | `scripts/figures.py` | `fig_pipeline.pdf`, `fig_clubs_marking.pdf`, `fig_coach_changes.pdf` |

`notebooks/abstract_figures.ipynb` holds the same plotting code inline for editing; rebuild and run it with
`python -m scripts.figures_notebook` after changing `scripts/figures.py`.

Library code is in `formations/`: tracking data and direction of play (`tracking.py`), phases, shapes and line-up
segments (`phases.py`), role alignment and the earth mover's distance (`roles.py`), the distance-based decomposition
(`decomposition.py`) and the marking HMM (`marking_hmm.py`).

## Where the numbers in the abstract come from

| Claim | Table (`results/tables`) |
|---|---|
| 99% of label changes at a substitution or half-time; same label in and out of possession | `label_lineup.csv` (`recall` of own substitutions + half-time; `same_label_in_possession`) |
| Three quarters phase noise; label 18% / 11%, beyond team 7% / 4%; team 21% / 30%; match 48% / 41% (mid-block / build-up) | `decomposition.csv` (`share_stable_corrected`; label and match from "label first", team and label beyond team from "team first"; noise = 1 - sum of `share_total_corrected`) |
| 23% of mid-block defender-time man-marking | `marking_states.csv` |
| Split-half reliability 0.95 | `marking_reliability.csv` (`man`, `rho_half`) |
| Placebo attackers marked six to twelve times less | `marking_placebo.csv` |
| Heidenheim, Stuttgart and Bayern most man-oriented | `marking_clubs.csv`, `clubs.csv` |
| Man-marking barely moves the average block but makes it unstable (rank correlation 0.66) | `instability_summary.csv` (spread); `instability_offset.csv` (`offset_corrected`), `instability_direction.csv` |
| Blind search finds Mainz, Wolfsburg, Augsburg; 7 of 9 testable coach changes split the shape (p < 0.02); Mainz and Frankfurt | `coach_blind_search.csv`, `coach_changes.csv` |

## Methods in brief

- **Phases**: the DFL phases of `PHASES_FILE`. An out-of-possession phase ends at its first break: at least 6 of the
  10 outfield players bypassed by the ball and the block's centroid retreating towards its own goal faster than
  2 m/s for 0.4 s (`formations/breaks.py`); cut phases with less than 4 s of intact play are dropped. This removes
  the recovery runs after a ball over the block, which are neither the block's shape nor its marking (26% of
  high-press, 26% of mid-block and 33% of low-block time, `breaks.csv`).
- **Shape of a phase**: every outfield player's mean position over the phase, in the team's direction of play
  (orientation per half from the teams' mean x), centred and scaled to unit spread per axis, so only the arrangement
  counts. Shapes are compared by the earth mover's distance after optimal (Hungarian) role assignment.
- **Decomposition**: the EMD matrix of all phases of a type is split, as in a permutational analysis of variance
  (McArdle & Anderson 2001), into nested terms label, team, team-match and line-up segment, with the phase-to-phase
  noise as residual. Terms with many levels are corrected for the noise they absorb by chance (one residual mean
  square per degree of freedom).
- **Marking HMM**: per defender and 5 Hz frame, states man-marking attacker k (10), zonal, pressing, recovery run and
  out of shape, with Gaussian emissions of position and velocity relative to the attacker, the block slot or the
  ball, and proximity-driven transitions. Fitted by EM on the mid-block (20% of the matches held out); scored on all
  out-of-possession phases with frozen parameters and against placebo attackers.
