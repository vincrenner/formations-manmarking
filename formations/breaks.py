"""Cutting out-of-possession phases at the first break of the block.

A DFL block phase (Angriffs-, Mittelfeld-, Abwehrpressing) keeps its label while a long
ball or a run beats the block. What follows, defenders sprinting back next to attackers,
is neither the block's shape nor its marking. Each such phase therefore ends at its first
break.

Break, on the 5 Hz frames of the phase in which the opponent has the ball and it is in
play, in the team's direction of play (own goal at -x): at least BYPASS_N of the ten
outfield players are bypassed (the ball is closer to the own goal) and their centroid
moves towards the own goal faster than RETREAT_SPEED, for BREAK_FRAMES consecutive
frames. The speed condition separates a beaten block from a settled low block defending
its box; a ball behind the back line implies at least eight bypassed players, so it needs
no condition of its own. Any phase (cut or not, build-up included) with less than
MIN_SECONDS of intact play is dropped; otherwise phases without a break are unchanged.
"""

import numpy as np

from config import FPS

BREAK_FRAMES = 2  # 0.4 s at 5 Hz
BYPASS_N = 6
RETREAT_SPEED = 2.0  # [m/s]
MIN_SECONDS = 4.0


def first_break(D, B, frame_n):
    """Index of the first break frame, or None.

    Args:
        D: [T, 10, 2] outfield positions, own goal at -x.
        B: [T, 2] ball position, same frame.
        frame_n: [T] frame numbers (for the centroid velocity).
    """
    if len(D) < BREAK_FRAMES:
        return None
    vx = np.gradient(D[..., 0].mean(axis=1), frame_n / FPS)
    bypassed = (D[..., 0] > B[:, None, 0]).sum(axis=1)
    brk = (bypassed >= BYPASS_N) & (vx < -RETREAT_SPEED)
    run = np.convolve(brk.astype(int), np.ones(BREAK_FRAMES, int), "valid")
    run = run == BREAK_FRAMES
    return int(np.argmax(run)) if run.any() else None


def phase_break(stream, phase):
    """Frame number of the first break of an out-of-possession phase, or None.

    Args:
        stream: The team's tracking.TeamStream of the phase's half.
        phase: Row with StartFrame and EndFrame (half-open).
    """
    s = stream
    in_phase = (s.frame_n >= phase.StartFrame) & (s.frame_n < phase.EndFrame)
    m = in_phase & ~s.has_ball & s.alive
    D = s.pos[m].astype(float)
    B = s.ball[m].astype(float)
    frame_n = s.frame_n[m]
    # the ten best-covered outfield players, frames where all of them and the ball are
    # tracked
    keep = np.argsort(-(~np.isnan(D[..., 0])).mean(axis=0), kind="stable")[:10]
    D = D[:, keep]
    if D.shape[1] < 10:
        return None
    ok = ~np.isnan(D[..., 0]).any(axis=1) & ~np.isnan(B[:, 0])
    t = first_break(D[ok], B[ok], frame_n[ok])
    return None if t is None else int(frame_n[ok][t])
