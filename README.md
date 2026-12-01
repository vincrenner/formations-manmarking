# Beyond Tactical Formations: Man-Orientation and the Variability of Team Shape

Code for the paper of the same title (`paper.pdf`): how much of a team's defensive shape its formation label
explains, which teams mark players rather than space, and whether man-marking changes the shape a team defends in or
only how consistent it is. Bundesliga 2025/26, all 306 matches, mid-block phases.

> [!IMPORTANT]
> **The data are not public.** The analysis uses official tracking data of the Deutsche Fußball Liga (DFL), recorded
> with TRACAB, and phases of play with formation labels. Licensing agreements do not allow us to publish them, so this
> repository contains the code only and the results cannot be reproduced without access to the data.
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
| Phases | `PHASES_FILE` | Phases of play with formation labels, one season: `MatchId`, `TeamId`, `PhaseId`, `Type` (`Spielaufbau` = build-up, `Mittelfeldpressing` = mid-block, `Abwehrpressing` = low block, `Angriffspressing` = high press), `StartFrame`, `EndFrame` (half-open), `formation` |

Shipped with the repository: `data/clubs.json` (DFL club ids and names), `data/coach_changes.csv` (the season's
coach changes, from public sources) and `formations/efpi_templates.json` (the formation templates of the EFPI
baseline).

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

| Step | Script | Output (`results/tables`, `results/figures`) |
|---|---|---|
| Out-of-possession phases cut at the first break of the block; phases under 4 s dropped (Section 2.1.2) | `scripts/cut_breaks.py` | `data/cache/phases_cut.parquet`, `breaks.csv` |
| Phase mean positions, substitutions, match times and dates | `scripts/prepare.py` | `data/cache` |
| Label changes vs substitutions and half-time (Sections 2.1.1, 3.1) | `scripts/label_lineup.py` | `label_lineup.csv` |
| Out-of-fold label templates, distance of each phase to its label (Appendix B) | `scripts/templates.py` | `template_scores.csv` |
| Baselines for the label templates: positions in metres, raw positions, EFPI, chance (Appendix B) | `scripts/efpi.py` | `template_baselines.csv` |
| EMD between all phases, noise-corrected sequential decomposition (Sections 2.2, 3.1, Appendix D) | `scripts/decomposition.py` | `decomposition.csv` |
| Half-sample intervals of the decomposition, commonality split for Figure 3 | `scripts/decomposition_ci.py` | `decomposition_ci.csv` |
| Marking HMM: features, EM fit on the mid-block (20% of matches held out), scoring, also against placebo attackers (Sections 2.3, 3.2, Appendix C) | `scripts/marking.py` | `marking_states.csv`, `marking_clubs.csv`, `marking_lines.csv` |
| Split-half reliability and placebo attackers (Section 3.2, Appendix C.6) | `scripts/marking_checks.py` | `marking_reliability.csv`, `marking_placebo.csv` |
| Man-marking vs block spread and vs distance of the mean shape to the label (Section 3.3) | `scripts/instability.py` | `instability*.csv`, `clubs.csv` |
| Coach changes: PERMANOVA R² of shape and man-marking share against splits within single tenures (Section 3.4, Appendix E) | `scripts/coach_changes.py` | `coach_changes.csv`, `coach_changes_overall.csv` |
| Figure 1: one label, three shapes | `scripts/label_shape_figure.py` | `fig_label_shape.pdf` |
| Figure 2: from tracking data to the shape representation | `scripts/shape_figure.py` | `fig_shape.pdf` |
| Figure 3: split of the variation between mid-block phases | `scripts/decomposition_figure.py` | `fig_decomposition.pdf` |
| Figures 4–6: man-marking per club, man-marking vs block spread, coach changes | `scripts/figures.py` | `fig_clubs_marking.pdf`, `fig_marking_instability.pdf`, `fig_coach_changes.pdf` |
| Figure A.1: label templates | `scripts/templates_figure.py` | `fig_templates.pdf` |

Library code is in `formations/`: tracking data and direction of play (`tracking.py`), breaks of the block
(`breaks.py`), phases, shapes and line-up segments (`phases.py`), role alignment and the earth mover's distance
(`roles.py`), the distance-based decomposition (`decomposition.py`), the EFPI baseline (`efpi.py`) and the marking HMM
(`marking_hmm.py`). Constants (frame rate, shape scaling, minimum coverage) are in `config.py`.

## Where the numbers in the paper come from

| Claim | Section | Table (`results/tables`) |
|---|---|---|
| 274 label changes, 99.3% within three minutes of a substitution or half-time; 8% of substitutions and half-times come with a new label; same label in and out of possession | 2.1.1, 3.1 | `label_lineup.csv` (`n_changes`; `recall` and `precision` of own substitutions + half-time; `same_label_in_possession`) |
| 65% of mid-block phases contain a break, 74% of mid-block time kept | 2.1.2 | `breaks.csv` |
| Label 18% of the stable variation (label first), 7% beyond the team; team 21%; match 48%; line-up 23%; three quarters within the line-up (Table A5) | 3.1, D.2 | `decomposition.csv` (`share_stable_corrected`; within line-up = 1 − sum of `share_total_corrected`) |
| Intervals of Figure 3 | 3.1 | `decomposition_ci.csv` |
| 21% man-marking, 44% zonal, 33% out of shape, 1.5% pressing, 0.6% recovering | 3.2 | `marking_states.csv` |
| Club shares (Heidenheim, Stuttgart, Bayern most; St. Pauli least) | 3.2 | `marking_clubs.csv`, `clubs.csv` |
| Split-half reliability ρ = 0.95 | 3.2 | `marking_reliability.csv` (`man`, `rho_half`) |
| Back line 24%, midfield 21%, front line 17% | 3.2 | `marking_lines.csv` |
| Placebo attackers 2.5%, 3.8%, 1.8% (six to twelve times less) | C.6 | `marking_placebo.csv` |
| Fitted HMM parameters (Tables A2, A3), training log-likelihood −7.19 | C.5 | `data/cache/hmm/mid/model.json`, `fit.json` |
| Man-marking vs block spread ρ = 0.73 over team-matches, 0.87 over clubs | 3.3 | `instability_summary.csv` (`spread`) |
| Distance of the mean shape to the label template vs man-marking: ρ = 0.00 corrected, 0.22 uncorrected | 3.3 | `instability_offset.csv` (`offset_corrected`, `offset`; `team_matches`) |
| Coach changes, Table 2; thresholds 0.16 (shape) and 0.34 (man-marking) from 470 within-tenure splits; Frankfurt 19% → 37% | 3.4 | `coach_changes.csv`, `coach_changes_overall.csv` |
| Macro F1 and back line: templates 0.22 / 75%, positions in metres 0.21 / 74%, EFPI 0.20 / 73%, chance 0.13 / 52%, raw positions 0.09 (Table A1) | B | `template_baselines.csv` (mid-block rows) |

## Methods in brief

- **Phases**: the phases of `PHASES_FILE`. An out-of-possession phase ends at its first break: at least 6 of the
  10 outfield players bypassed by the ball and the block's centroid retreating towards its own goal faster than
  2 m/s for 0.4 s (`formations/breaks.py`). Phases with less than 4 s of intact play are dropped. Only the eight
  labels with at least 100 mid-block phases are kept.
- **Shape of a phase**: every outfield player's mean position over the phase, in the team's direction of play
  (orientation per half from the teams' mean x), centred and scaled to unit spread per axis, so only the arrangement
  counts. Shapes are compared by the earth mover's distance after optimal (Hungarian) assignment of players.
- **Decomposition**: the squared EMDs between all mid-block phases are split, as in a distance-based analysis of
  variance (Gower & Krzanowski 1999), into the sequential terms label, team, team-match and line-up segment, with the
  phase-to-phase variation as residual, in two orders (label first, team first). Each term is corrected for the
  variation it absorbs by chance (one residual mean square per group it adds).
- **Marking HMM**: per defender and 5 Hz frame, states man-marking attacker k (10), zonal, pressing, recovering and
  out of shape, with Gaussian emissions of position and velocity relative to the attacker, the zonal slot or the
  ball, and distance-dependent pick-up and hand-off transitions. Fitted by EM on the mid-block (20% of the matches
  held out) and scored with frozen parameters, also against placebo attackers.
- **Coach changes**: per team-match, the mean mid-block shape and the man-marking share; the PERMANOVA R² of the
  split at the change between the outgoing and incoming coach's tenures, against all splits within single tenures.
