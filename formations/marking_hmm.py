"""Man-marking, zonal and out-of-shape states of every defender: a hidden Markov model
for open play.

Skeleton after Groom et al. (arXiv 2601.00748), changed for open play. Per defender j of
an out-of-possession phase, 5 Hz frames with the ball in play and ten tracked outfield
players on both sides, the hidden state is one of
- man-marking attacker k (10 states): position ~ N(attacker k + offset, S_m), velocity ~
  N(attacker k's velocity, V_m) (as in Franks et al. 2015);
- zonal: position ~ N(block centroid + slot, S_z), velocity ~ N(block velocity - k_rev *
  (position - anchor), V_z), i.e. moving with the block and back towards the slot;
- pressing: position ~ N(ball + offset, S_p), velocity ~ N(ball velocity, V_p);
  unavailable without the ball;
- recovery: only while bypassed (the ball is closer to the own goal than the defender):
  position ~ N(ball + offset), velocity ~ N(mu, V), a run back towards the own goal;
- out of shape (roam): broad around the zonal anchor (sd at least twice the zonal one),
  moving with the block, so that man-marking is not the fallback for any defender away
  from his slot.

Velocities are taken over +-0.4 s (WINDOW_H). Man and zonal share one position
covariance, so a defender standing still next to a still attacker is decided by the
transitions, not by the narrower density.

Zonal slot: the mean block-relative position over the phase, shrunk towards the player's
habitual slot (his mean block-relative position over his other phases of the same match
and block type, leave-one-out) with the weight of SHRINK_FRAMES frames.

Transitions are tied by type, so the identity of an attacker carries no information, and
proximity-driven: zonal -> man k with probability rate * exp(-d^2 / 2 sigma^2), d =
distance of attacker k to the defender's zonal anchor (a player picks up whoever enters
his zone); man k -> man l likewise by the distance between the two attackers
(hand-offs); the initial man prior is split by the same kernel. All parameters are
fitted by EM on the mid-block.
"""

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from tqdm import tqdm

from formations.tracking import MissingTrackingError, OrientationError, match_streams

DT = 0.2  # s between 5 Hz frames
MIN_FRAMES = 20  # a phase needs at least 4 s of clean frames

# proximity kernels [m]: attacker to the defender's zonal anchor (pick-up) and
# between two attackers (hand-off)
SIGMA_PICKUP = 4.0
SIGMA_HANDOFF = 3.0

WINDOW_H = 2  # velocities over +-2 frames = +-0.4 s

# weight of the habitual slot, in frames (10 s), when a phase's own slot is estimated
SHRINK_FRAMES = 50.0

# bins of the summed proximity kernel, for the M-step of the proximity transitions
KBINS = np.linspace(0, 10, 401)


# ----------------------------------------------------------------------------- features
def velocity(P, h=1):
    """Velocity [m/s] of [T, ..., 2] positions over a window of +-h frames.

    h=1 gives central differences; at the ends the window is one-sided.
    """
    T = len(P)
    t = np.arange(T)
    hi, lo = np.minimum(t + h, T - 1), np.maximum(t - h, 0)
    return (P[hi] - P[lo]) / ((hi - lo) * DT).reshape(-1, *[1] * (P.ndim - 1))


def _worker(task):
    """Features of a match's phases: defenders D and attackers O [T, 10, 2] and the
    ball B [T, 2], all in the defenders' frame (own goal at -x)."""
    match_id, match_phases = task
    try:
        streams, _ = match_streams(match_id, match_phases)
    except (MissingTrackingError, OrientationError, ValueError) as e:
        print(f"{match_id}: {e}")
        return []
    out = []
    for phase in match_phases.itertuples():
        # the defending team's stream for the half the phase is in, and the opponent's
        own = [
            s
            for (t, sec), s in streams.items()
            if t == phase.TeamId and s.frame_n[0] <= phase.StartFrame <= s.frame_n[-1]
        ]
        if not own:
            continue
        own = own[0]
        opp_key = [k for k in streams if k[1] == own.section and k[0] != phase.TeamId]
        opp = streams[opp_key[0]]

        # frames of the phase with the opponent in possession and the ball in play;
        # the opponent's positions are rotated into the defenders' frame (sign flip)
        in_phase = (own.frame_n >= phase.StartFrame) & (own.frame_n < phase.EndFrame)
        m = in_phase & ~own.has_ball & own.alive
        D = own.pos[m].astype(float)
        O = -opp.pos[m].astype(float)
        B = own.ball[m].astype(float)

        # the ten players of each side tracked longest
        keepD = np.argsort(-(~np.isnan(D[..., 0])).mean(axis=0), kind="stable")[:10]
        keepO = np.argsort(-(~np.isnan(O[..., 0])).mean(axis=0), kind="stable")[:10]
        D, O = D[:, keepD], O[:, keepO]
        if D.shape[1] < 10 or O.shape[1] < 10:
            continue

        # frames in which all twenty are tracked
        good = ~np.isnan(D[..., 0]).any(axis=1) & ~np.isnan(O[..., 0]).any(axis=1)
        if good.sum() < MIN_FRAMES:
            continue

        # the longest run of good frames, so that velocities are meaningful
        idx = np.flatnonzero(good)
        run = max(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1), key=len)
        if len(run) < MIN_FRAMES:
            continue
        D, O, B = D[run], O[run], B[run]

        r = D - D.mean(axis=1, keepdims=True)  # positions relative to the block
        out.append(
            dict(
                sample_id=phase.sample_id,
                T=len(run),
                D=D.astype(np.float32),
                O=O.astype(np.float32),
                B=B.astype(np.float32),
                pid=np.asarray(own.person_id)[keepD].astype(str),
                # depth rank of each defender in the phase, 0 = deepest
                x_rank=np.argsort(np.argsort(np.median(r[..., 0], axis=0))),
            )
        )
    return out


def extract(phases, out_dir, workers=20):
    """Features of the given out-of-possession phases, saved in out_dir.

    D, O, B (.npy, [frames, ...], phases concatenated in order of length), x_rank and
    pid ([phases, 10]), and index.parquet (sample_id, T, offset).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    feats = []
    with Pool(workers) as pool:
        for r in tqdm(
            pool.imap_unordered(_worker, list(phases.groupby("MatchId"))),
            total=phases.MatchId.nunique(),
            desc="features",
        ):
            feats.extend(r)

    # phases sorted by length, so that batches of similar length need little padding
    feats.sort(key=lambda d: (d["T"], d["sample_id"]))
    index = pd.DataFrame(
        {"sample_id": [d["sample_id"] for d in feats], "T": [d["T"] for d in feats]}
    )
    # phase p occupies rows offset[p] : offset[p] + T[p] of the frame arrays
    index["offset"] = np.concatenate([[0], np.cumsum(index["T"].to_numpy())[:-1]])
    for k in ("D", "O", "B"):
        np.save(out_dir / f"{k}.npy", np.concatenate([d[k] for d in feats]))
    np.save(out_dir / "x_rank.npy", np.stack([d["x_rank"] for d in feats]))
    np.save(out_dir / "pid.npy", np.stack([d["pid"] for d in feats]))
    index.to_parquet(out_dir / "index.parquet")
    print(f"{len(index)} phases, {index['T'].sum()} frames -> {out_dir}")


def load_features(out_dir, attackers="O"):
    """(index, {D, O, B} memory-mapped).

    attackers: file name of the attacker array (O, or a placebo such as O_null).
    """
    idx = pd.read_parquet(out_dir / "index.parquet")
    feats = {k: np.load(out_dir / f"{k}.npy", mmap_mode="r") for k in ("D", "B")}
    feats["O"] = np.load(out_dir / f"{attackers}.npy", mmap_mode="r")
    return idx, feats


def habit_slots(feats, idx, pid, groups, min_frames=50):
    """Each player's habitual block-relative position, [n_phases, 10, 2].

    His mean over the other phases of the same match, team and group (block type),
    leave-one-out. Falls back to all his other phases of the match, then to the phase
    median. groups: [n_phases] labels; match and team are read from the sample id.
    """
    # per phase and defender: sum and median of the block-relative positions
    n = len(idx)
    S = np.zeros((n, 10, 2))
    N = idx["T"].to_numpy()[:, None].repeat(10, 1).astype(float)
    med = np.zeros((n, 10, 2))
    for p in range(n):
        o, T = idx.offset.iat[p], idx["T"].iat[p]
        D = np.asarray(feats["D"][o : o + T], dtype=float)
        r = D - D.mean(axis=1, keepdims=True)
        S[p] = r.sum(0)
        med[p] = np.median(r, axis=0)

    # one row per (phase, defender), keyed by match_team, group and person id
    mt = idx.sample_id.str.split("_").str[:2].str.join("_").to_numpy()
    keys = pd.DataFrame(
        {
            "mt": np.repeat(mt, 10),
            "g": np.repeat(np.asarray(groups), 10),
            "pid": pid.ravel(),
        }
    )
    out = med.copy()
    s_flat, n_flat = S.reshape(-1, 2), N.ravel()

    # leave-one-out mean: (sum over the key - own sum) / (frames of the key - own
    # frames);
    # the finer level comes last, so it wins where it has enough frames
    for cols in (["mt", "pid"], ["mt", "g", "pid"]):
        grp = keys.groupby(cols, sort=False).ngroup().to_numpy()
        tot_s = np.stack([np.bincount(grp, weights=s_flat[:, a]) for a in range(2)], 1)
        tot_n = np.bincount(grp, weights=n_flat)
        rest_n = tot_n[grp] - n_flat
        ok = rest_n >= min_frames
        loo = (tot_s[grp] - s_flat) / np.maximum(rest_n, 1)[:, None]
        o_flat = out.reshape(-1, 2)
        o_flat[ok] = loo[ok]
    return out


def split_matches(idx, seed=42):
    """(training, held-out) phase positions: 20% of the matches held out."""
    match_of = idx.sample_id.str.split("_").str[0]
    m = np.sort(match_of.unique())
    np.random.default_rng(seed).shuffle(m)
    held = set(m[: round(0.2 * len(m))])
    test = match_of.isin(held).to_numpy()
    return np.flatnonzero(~test), np.flatnonzero(test)


# -------------------------------------------------------------------------------- model
def gauss_logpdf(x, mu, cov):
    """Log density of rows of x [..., d] under N(mu, cov); NaN rows -> NaN."""
    d = x.shape[-1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (x - mu).reshape(-1, d).T).T.reshape(x.shape)
    return (
        -0.5 * (z**2).sum(-1) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)
    )


def phase_arrays(feats, idx, p, h=1):
    """Positions and velocities (window +-h frames) of phase p.

    Returns D, O [T, 10, 2], their velocities VD, VO, the block centroid c [T, 2] and
    its velocity Vc, the ball B [T, 2] and its velocity VB (NaN without the ball).
    """
    o, T = idx.offset.iat[p], idx["T"].iat[p]
    D = np.asarray(feats["D"][o : o + T], dtype=float)
    O = np.asarray(feats["O"][o : o + T], dtype=float)
    B = np.asarray(feats["B"][o : o + T], dtype=float)
    c = D.mean(axis=1)
    return D, O, velocity(D, h), velocity(O, h), c, velocity(c, h), B, velocity(B, h)


def bypassed(D, B):
    """[T, 10]: the ball is closer to the own goal (-x) than the defender.

    False where the ball is not tracked (NaN comparisons are False).
    """
    return D[..., 0] > B[:, None, 0]


def kernel_bin(K):
    """Index of the KBINS bin of summed kernel values K."""
    return np.clip(np.digitize(K, KBINS) - 1, 0, len(KBINS) - 2)


def fit_row(n_rate, n_const, w_bins, rate0, const0):
    """M-step of a proximity row of the transition matrix.

    P(-> target l) = rate * kappa_l, P(-> other state type i) = c_i and P(stay) = 1 -
    rate * K - sum(c), K the summed kernel. n_rate, n_const: expected transition counts;
    w_bins: expected stay counts binned by K (KBINS).
    """
    # bin centres of K with any expected stay mass
    Kc = 0.5 * (KBINS[1:] + KBINS[:-1])
    keep = w_bins > 0
    Kc, w = Kc[keep], w_bins[keep]
    n_const = np.asarray(n_const, float)

    def nll(x):  # parameters on log scale, so they stay positive
        r, c = np.exp(x[0]), np.exp(x[1:])
        stay = 1 - r * Kc - c.sum()
        if (stay <= 0).any():
            return 1e30
        return -(n_rate * x[0] + (n_const * x[1:]).sum() + (w * np.log(stay)).sum())

    x0 = np.log(np.maximum(np.r_[rate0, const0], 1e-6))
    x = minimize(
        nll,
        x0,
        method="Nelder-Mead",
        options=dict(xatol=1e-6, fatol=1e-3, maxiter=4000),
    ).x
    return float(np.exp(x[0])), np.exp(x[1:])


class MarkingHMM:
    # the fitted emission parameters, saved and loaded with the model
    # fmt: off
    PARAMS = (
        "off_m", "cov_m", "cov_vm",  # man-marking
        "cov_z", "cov_vz", "k_rev",  # zonal
        "off_p", "cov_p", "cov_vp",  # pressing
        "off_r", "cov_r", "mu_vr", "cov_vr",  # recovery run
        "cov_o", "cov_vo",  # out of shape
    )
    # fmt: on

    def __init__(self):
        # states 0-9: marking attacker 0-9; then zonal, pressing, recovery, out of shape
        self.zonal, self.press, self.recovery, self.roam = 10, 11, 12, 13
        self.S = 14
        self.h = WINDOW_H
        self.no_self = (
            False  # placebo with teammates as "attackers": nobody marks himself
        )

        # Initial emission parameters, in metres and metres per second. The defenders
        # attack towards +x, so their own goal is at -x.
        # man-marking: goal-side of the attacker, moving with him
        self.off_m = np.array([-1.5, 0.0])
        self.cov_m = np.eye(2) * 2.0**2
        self.cov_vm = np.eye(2) * 1.0**2
        # zonal: around the slot, moving with the block
        self.cov_z = np.eye(2) * 2.5**2
        self.cov_vz = np.eye(2) * 1.0**2
        self.k_rev = np.array([0.2, 0.2])  # 1/s: pull back towards the slot
        # pressing: close to the ball, moving with it
        self.off_p = np.array([-2.0, 0.0])
        self.cov_p = np.eye(2) * 2.0**2
        self.cov_vp = np.eye(2) * 1.5**2
        # recovery run: goal-side of the ball, running back towards the own goal
        self.off_r = np.array([6.0, 0.0])
        self.cov_r = np.eye(2) * 8.0**2
        self.mu_vr = np.array([-4.0, 0.0])
        self.cov_vr = np.eye(2) * 2.0**2
        # out of shape: broad around the slot
        self.cov_o = np.eye(2) * 8.0**2
        self.cov_vo = np.eye(2) * 2.0**2

        # Transitions. The man and zonal rows are rates per unit of proximity kernel
        # (handoff, pickup) or constants, staying is the remainder; the other rows are
        # plain probabilities.
        self.trans = {
            "man": dict(
                handoff=0.02, zonal=0.02, press=0.004, recovery=0.01, roam=0.005
            ),
            "zonal": dict(pickup=0.02, press=0.002, recovery=0.01, roam=0.005),
            "press": dict(man=0.05, zonal=0.05, stay=0.87, recovery=0.02, roam=0.01),
            "recovery": dict(man=0.03, zonal=0.05, press=0.02, stay=0.89, roam=0.01),
            "roam": dict(man=0.03, zonal=0.05, press=0.01, stay=0.90, recovery=0.01),
        }
        self.prior = dict(man=0.3, zonal=0.6, press=0.1, recovery=0.0, roam=0.02)

        self.slots = None  # zonal slot per (phase, defender), [n_phases, 10, 2]
        self.anchor = None  # habitual slots the phase slots are shrunk towards

    def others(self):
        """(state index, name) of the states besides man and zonal."""
        return [(self.press, "press"), (self.recovery, "recovery"), (self.roam, "roam")]

    def init_slots(self, feats, idx, anchor):
        self.anchor = anchor
        self.slots = anchor.copy()

    # ---- transitions
    def matrices(self):
        """Static log transition matrix [S, S] and log initial distribution [S].

        The man and zonal rows are placeholders here; they depend on who is near whom
        and are rebuilt per frame in step_logA.
        """
        A, t = np.zeros((self.S, self.S)), self.trans
        for k in range(10):
            A[k, k] = 1.0
        A[self.zonal, self.zonal] = 1.0

        for s, name in self.others():
            A[s, :10] = t[name]["man"] / 10  # tied: no attacker is preferred
            A[s, self.zonal] = t[name]["zonal"]
            A[s, s] = t[name]["stay"]
            for s2, name2 in self.others():
                if s2 != s:
                    A[s, s2] = t[name].get(name2, 0.0)
        A /= A.sum(1, keepdims=True)

        pi = np.zeros(self.S)
        pi[:10] = self.prior["man"] / 10
        pi[self.zonal] = self.prior["zonal"]
        for s, name in self.others():
            pi[s] = self.prior[name]
        return np.log(A + 1e-300), np.log(pi / pi.sum() + 1e-300)

    def step_logA(self, logA, aux, t):
        """[B, S, S] log transitions into frame t, with the man and zonal rows from the
        proximity kernels at t."""
        tm, tz = self.trans["man"], self.trans["zonal"]
        kz = aux["Kz"][:, t]  # [B, 10] attacker k near the defender's zonal anchor
        ko = aux["Ko"][aux["rep"], t]  # [B, 10, 10] attackers k, l near each other
        B = kz.shape[0]

        A = np.broadcast_to(np.exp(logA), (B, self.S, self.S)).copy()
        A[:, :10, :10] = (
            tm["handoff"] * ko
        )  # man k -> man l: hand-off to a close attacker
        A[:, :10, self.zonal] = tm["zonal"]
        A[:, self.zonal, :10] = tz["pickup"] * kz  # zonal -> man k: k enters the zone
        for s, name in self.others():
            A[:, :10, s] = tm[name]
            A[:, self.zonal, s] = tz[name]

        # staying is whatever probability is left
        rest_m = sum(v for k, v in tm.items() if k != "handoff")
        rest_z = sum(v for k, v in tz.items() if k != "pickup")
        ii = np.arange(10)
        A[:, ii, ii] = np.maximum(1 - tm["handoff"] * ko.sum(-1) - rest_m, 1e-9)
        stay_z = 1 - tz["pickup"] * kz.sum(-1) - rest_z
        A[:, self.zonal, self.zonal] = np.maximum(stay_z, 1e-9)
        return np.log(A + 1e-300)

    def initial(self, logpi, aux):
        """[B, S] initial log probabilities; the man prior is split among the attackers
        by their closeness to the zonal anchor."""
        lp = np.broadcast_to(logpi, (len(aux["Kz"]), self.S)).copy()
        k0 = aux["Kz"][:, 0] + 1e-3
        lp[:, :10] = np.log(self.prior["man"] + 1e-300) + np.log(
            k0 / k0.sum(-1, keepdims=True)
        )
        return lp

    # ---- emissions
    def emissions(self, feats, idx, phases, T_max):
        """Log emission densities [n_phases * 10, T_max, S] of a batch of phases (one
        row per defender, padded with 0), and the proximity kernels for the
        transitions."""
        B = len(phases) * 10
        E = np.zeros((B, T_max, self.S))
        aux = dict(
            Kz=np.zeros((B, T_max, 10)),
            Ko=np.zeros((len(phases), T_max, 10, 10)),
            rep=np.repeat(np.arange(len(phases)), 10),  # defender row -> phase
        )
        zero = np.zeros(2)
        for i, p in enumerate(phases):
            D, O, VD, VO, c, Vc, Bl, VB = phase_arrays(feats, idx, p, self.h)
            T = len(D)
            rows = slice(i * 10, (i + 1) * 10)

            # man-marking attacker k: position and velocity relative to k; [T, j, k]
            rel = D[:, :, None, :] - O[:, None, :, :]
            vrel = VD[:, :, None, :] - VO[:, None, :, :]
            lm = gauss_logpdf(rel, self.off_m, self.cov_m) + gauss_logpdf(
                vrel, zero, self.cov_vm
            )
            if self.no_self:
                lm[:, np.arange(10), np.arange(10)] = -1e6
            E[rows, :T, :10] = np.transpose(lm, (1, 0, 2))

            # zonal: at the slot and moving with the block, drifting back towards the
            # slot
            e = D - c[:, None, :] - self.slots[p][None]
            ve = VD - Vc[:, None, :] + self.k_rev * e
            lz = gauss_logpdf(e, zero, self.cov_z) + gauss_logpdf(ve, zero, self.cov_vz)
            E[rows, :T, self.zonal] = lz.T

            # pressing: near the ball and moving with it; unavailable without the ball
            lp = gauss_logpdf(D - Bl[:, None, :], self.off_p, self.cov_p)
            lp = lp + gauss_logpdf(VD - VB[:, None, :], zero, self.cov_vp)
            E[rows, :T, self.press] = np.where(np.isnan(lp), -1e6, lp).T

            # recovery run: only possible while the ball is behind the defender
            lr = gauss_logpdf(D - Bl[:, None, :], self.off_r, self.cov_r)
            lr = lr + gauss_logpdf(VD, self.mu_vr, self.cov_vr)
            ok = bypassed(D, Bl) & ~np.isnan(lr)
            E[rows, :T, self.recovery] = np.where(ok, np.nan_to_num(lr), -1e6).T

            # out of shape: broad around the slot, moving with the block
            lo = gauss_logpdf(e, zero, self.cov_o)
            lo = lo + gauss_logpdf(VD - Vc[:, None, :], zero, self.cov_vo)
            E[rows, :T, self.roam] = lo.T

            # proximity kernels: attackers near the zonal anchor (centroid + slot) ...
            anchor = D - e
            d2 = ((anchor[:, :, None] - O[:, None]) ** 2).sum(-1)  # [T, j, k]
            aux["Kz"][rows, :T] = np.exp(-d2 / (2 * SIGMA_PICKUP**2)).transpose(1, 0, 2)
            # ... and attackers near each other
            do = ((O[:, :, None] - O[:, None]) ** 2).sum(-1)
            ko = np.exp(-do / (2 * SIGMA_HANDOFF**2))
            ko[:, np.arange(10), np.arange(10)] = 0
            aux["Ko"][i, :T] = ko
        return E, aux

    # ---- inference
    def forward_backward(self, E, lengths, logA, logpi, aux, stats=False):
        """Batched forward-backward in log space; padded frames are carried through.

        Returns gamma [B, T, S], xi [B, S, S] (summed over t) and ll [B]. With stats,
        also the expected stay counts of the proximity rows, binned by the summed kernel
        (zonal: pick-up kernel, man: hand-off kernel), for fit_row.
        """
        B, T_max, S = E.shape
        valid = np.arange(T_max)[None, :] < lengths[:, None]  # [B, T]

        # forward pass
        la = np.zeros((B, T_max, S))
        la[:, 0] = self.initial(logpi, aux) + E[:, 0]
        for t in range(1, T_max):
            prev = la[:, t - 1][:, :, None] + self.step_logA(logA, aux, t)
            step = logsumexp(prev, axis=1) + E[:, t]
            la[:, t] = np.where(valid[:, t][:, None], step, la[:, t - 1])
        ll = logsumexp(la[:, -1], axis=1)

        # backward pass, accumulating the expected transitions on the way
        lb = np.zeros((B, T_max, S))
        xi = np.zeros((B, S, S))
        wz, wm = np.zeros(len(KBINS) - 1), np.zeros(len(KBINS) - 1)
        for t in range(T_max - 2, -1, -1):
            lA = self.step_logA(logA, aux, t + 1)
            step = logsumexp(lA + (E[:, t + 1] + lb[:, t + 1])[:, None, :], axis=2)
            lb[:, t] = np.where(valid[:, t + 1][:, None], step, 0.0)
            m = valid[:, t + 1]
            if not m.any():
                continue
            x = np.exp(
                la[m, t][:, :, None]
                + lA[m]
                + (E[m, t + 1] + lb[m, t + 1])[:, None, :]
                - ll[m][:, None, None]
            )
            xi[m] += x
            if stats:
                Kz = aux["Kz"][m, t + 1].sum(-1)
                wz += np.bincount(
                    kernel_bin(Kz),
                    weights=x[:, self.zonal, self.zonal],
                    minlength=len(KBINS) - 1,
                )
                H = aux["Ko"][aux["rep"][m], t + 1].sum(-1)  # [m, 10]
                wm += np.bincount(
                    kernel_bin(H).ravel(),
                    weights=x[:, np.arange(10), np.arange(10)].ravel(),
                    minlength=len(KBINS) - 1,
                )

        gamma = np.exp(la + lb - ll[:, None, None]) * valid[..., None]
        if stats:
            return gamma, xi, ll, dict(wz=wz, wm=wm)
        return gamma, xi, ll

    def posteriors(self, feats, idx, batch, stats=False):
        """Forward-backward over a batch of phases.

        Returns gamma, xi, ll, (stay stats if stats,) lengths, aux.
        """
        logA, logpi = self.matrices()
        lengths = np.repeat(idx["T"].to_numpy()[batch], 10)
        E, aux = self.emissions(feats, idx, batch, lengths.max())
        out = self.forward_backward(E, lengths, logA, logpi, aux, stats=stats)
        return (*out, lengths, aux)

    def update_slots(self, feats, idx, batch, slots):
        """Zonal slots: mean block-relative position over the phase, shrunk towards the
        habitual slot with the weight of SHRINK_FRAMES frames."""
        for p in batch:
            D = phase_arrays(feats, idx, p)[0]
            r = D - D.mean(axis=1, keepdims=True)
            slots[p] = (r.sum(0) + SHRINK_FRAMES * self.anchor[p]) / (
                len(D) + SHRINK_FRAMES
            )

    # ---- EM
    @staticmethod
    def batches(idx, phases, max_frames=200_000):
        """Consecutive phases grouped into batches of at most max_frames defender-frames
        (idx is sorted by length, so phases in a batch have similar lengths)."""
        out, cur, frames = [], [], 0
        for p in phases:
            T = idx["T"].iat[p]
            if cur and frames + 10 * T > max_frames:
                out.append(cur)
                cur, frames = [], 0
            cur.append(p)
            frames += 10 * T
        if cur:
            out.append(cur)
        return out

    def _empty_accumulators(self):
        """Posterior-weighted sums of the E-step: weights g_*, first moments *1, second
        moments *2 (v: of velocities), and the transition statistics."""
        acc = dict(ll=0.0, n=0, xi=np.zeros((self.S, self.S)), pi=np.zeros(self.S))
        acc.update(wz=np.zeros(len(KBINS) - 1), wm=np.zeros(len(KBINS) - 1))
        for w in ("g_m", "g_z", "g_p", "g_r", "g_o"):
            acc[w] = 0.0
        for v in ("m1", "p1", "r1", "vr1"):
            acc[v] = np.zeros(2)
        for M in (
            "m2",
            "vm2",
            "e2",
            "Svv",
            "Sev",
            "See",
            "p2",
            "vp2",
            "r2",
            "vr2",
            "o2",
            "vo2",
        ):
            acc[M] = np.zeros((2, 2))
        return acc

    def _accumulate(self, acc, g, feats, idx, p):
        """Add the sufficient statistics of phase p, posteriors g [10, T, S]."""
        D, O, VD, VO, c, Vc, Bl, VB = phase_arrays(feats, idx, p, self.h)

        # man-marking: offset and spread relative to the marked attacker
        gm = np.transpose(g[:, :, :10], (1, 0, 2))  # [T, j, k]
        rel = D[:, :, None, :] - O[:, None, :, :]
        vrel = VD[:, :, None, :] - VO[:, None, :, :]
        acc["g_m"] += gm.sum()
        acc["m1"] += np.einsum("tjk,tjka->a", gm, rel)
        acc["m2"] += np.einsum("tjk,tjka,tjkb->ab", gm, rel, rel)
        acc["vm2"] += np.einsum("tjk,tjka,tjkb->ab", gm, vrel, vrel)

        # zonal: residual from the slot e, and the block-relative velocity ve
        gz = g[:, :, self.zonal].T  # [T, j]
        e = D - c[:, None, :] - self.slots[p][None]
        ve = VD - Vc[:, None, :]
        acc["g_z"] += gz.sum()
        acc["e2"] += np.einsum("tj,tja,tjb->ab", gz, e, e)
        acc["Svv"] += np.einsum("tj,tja,tjb->ab", gz, ve, ve)
        acc["Sev"] += np.einsum("tj,tja,tjb->ab", gz, e, ve)
        acc["See"] += np.einsum("tj,tja,tjb->ab", gz, e, e)

        # out of shape
        go = g[:, :, self.roam].T
        acc["g_o"] += go.sum()
        acc["o2"] += np.einsum("tj,tja,tjb->ab", go, e, e)
        acc["vo2"] += np.einsum("tj,tja,tjb->ab", go, ve, ve)

        # pressing and recovery: position relative to the ball (frames with the ball
        # only)
        relb = D - Bl[:, None, :]
        has_ball = ~np.isnan(relb).any(-1)
        relb = np.nan_to_num(relb)
        for s, pre in ((self.press, "p"), (self.recovery, "r")):
            gs = g[:, :, s].T * has_ball
            acc["g_" + pre] += gs.sum()
            acc[pre + "1"] += np.einsum("tj,tja->a", gs, relb)
            acc[pre + "2"] += np.einsum("tj,tja,tjb->ab", gs, relb, relb)
            if pre == "p":
                vb = np.nan_to_num(VD - VB[:, None, :])
                acc["vp2"] += np.einsum("tj,tja,tjb->ab", gs, vb, vb)
            else:
                acc["vr1"] += np.einsum("tj,tja->a", gs, VD)
                acc["vr2"] += np.einsum("tj,tja,tjb->ab", gs, VD, VD)

    def fit(self, feats, idx, phases, iters=20, log=print, checkpoint=None):
        """EM on the given phases; returns the log-likelihood per frame of each
        iteration."""
        history = []
        for it in range(iters):
            # E-step
            acc = self._empty_accumulators()
            new_slots = self.slots.copy()
            for batch in self.batches(idx, phases):
                gamma, xi, ll, st, lengths, aux = self.posteriors(
                    feats, idx, batch, stats=True
                )
                acc["ll"] += ll.sum()
                acc["n"] += lengths.sum()
                acc["xi"] += xi.sum(0)
                acc["pi"] += gamma[:, 0].sum(0)
                acc["wz"] += st["wz"]
                acc["wm"] += st["wm"]
                self.update_slots(feats, idx, batch, new_slots)
                for i, p in enumerate(batch):
                    T = idx["T"].iat[p]
                    self._accumulate(
                        acc, gamma[i * 10 : (i + 1) * 10, :T], feats, idx, p
                    )

            # M-step
            self.m_step(acc, new_slots)
            history.append(acc["ll"] / acc["n"])
            if checkpoint:
                checkpoint(history)
            log(
                f"iter {it + 1}: log-lik per frame {history[-1]:.4f} | {self.summary()}"
            )
        return history

    def summary(self):
        """One line with the fitted transitions and the main emission parameters."""
        rounded = lambda d, n: json.dumps({k: round(v, n) for k, v in d.items()})
        sd = lambda cov: np.round(np.sqrt(np.diag(cov)), 2)
        return (
            f"man {rounded(self.trans['man'], 4)} "
            f"zonal {rounded(self.trans['zonal'], 4)} | "
            f"man offset {np.round(self.off_m, 2)} "
            f"sd {sd(self.cov_m)} v sd {sd(self.cov_vm)} | "
            f"zonal v sd {sd(self.cov_vz)} k_rev {np.round(self.k_rev, 3)} | "
            f"prior {rounded(self.prior, 3)}"
        )

    def m_step(self, acc, new_slots):
        eps = 1e-3 * np.eye(2)  # keeps the covariances positive definite

        def mean_cov(w, m1, m2):
            mu = acc[m1] / acc[w]
            return mu, acc[m2] / acc[w] - np.outer(mu, mu) + eps

        # man and zonal share one position covariance, so a defender standing still next
        # to a still attacker is decided by the transitions, not by the narrower density
        self.off_m, cov_m = mean_cov("g_m", "m1", "m2")
        self.cov_vm = acc["vm2"] / acc["g_m"] + eps
        cov_z = acc["e2"] / acc["g_z"] + eps
        self.cov_m = self.cov_z = (acc["g_m"] * cov_m + acc["g_z"] * cov_z) / (
            acc["g_m"] + acc["g_z"]
        )

        # zonal velocity ve ~ -K e + noise, with K diagonal (pull back towards the slot)
        K = np.diag(-np.diag(acc["Sev"]) / np.diag(acc["See"]))
        self.k_rev = np.diag(K).copy()
        resid = acc["Svv"] + acc["Sev"].T @ K + K @ acc["Sev"] + K @ acc["See"] @ K
        self.cov_vz = resid / acc["g_z"] + eps

        if acc["g_p"] > 0:
            self.off_p, self.cov_p = mean_cov("g_p", "p1", "p2")
            self.cov_vp = acc["vp2"] / acc["g_p"] + eps
        if acc["g_r"] > 0:
            self.off_r, self.cov_r = mean_cov("g_r", "r1", "r2")
            self.mu_vr, self.cov_vr = mean_cov("g_r", "vr1", "vr2")
        if acc["g_o"] > 0:
            # floor: at least twice the zonal sd, so it stays the broad fallback
            var_o = np.maximum(np.diag(acc["o2"]) / acc["g_o"], 4 * np.diag(self.cov_z))
            var_vo = np.maximum(
                np.diag(acc["vo2"]) / acc["g_o"], 4 * np.diag(self.cov_vz)
            )
            self.cov_o = np.diag(var_o) + eps
            self.cov_vo = np.diag(var_vo) + eps
        self.slots = new_slots

        # transitions from the expected counts X[from, to]
        X, z, extra = acc["xi"], self.zonal, self.others()
        tm, tz = self.trans["man"], self.trans["zonal"]
        handoffs = X[:10, :10].sum() - np.trace(X[:10, :10])
        n_m = [X[:10, z].sum()] + [X[:10, s].sum() for s, _ in extra]
        r, c = fit_row(
            handoffs,
            n_m,
            acc["wm"],
            tm["handoff"],
            [tm["zonal"]] + [tm[n] for _, n in extra],
        )
        self.trans["man"] = dict(
            handoff=r, zonal=c[0], **{n: c[i + 1] for i, (_, n) in enumerate(extra)}
        )

        n_z = [X[z, s] for s, _ in extra]
        r, c = fit_row(
            X[z, :10].sum(), n_z, acc["wz"], tz["pickup"], [tz[n] for _, n in extra]
        )
        self.trans["zonal"] = dict(
            pickup=r, **{n: c[i] for i, (_, n) in enumerate(extra)}
        )

        for s, n in extra:
            row = dict(man=X[s, :10].sum(), zonal=X[s, z], stay=X[s, s])
            row.update({n2: X[s, s2] for s2, n2 in extra if s2 != s})
            self.trans[n] = {k: v / sum(row.values()) for k, v in row.items()}

        P = acc["pi"]
        self.prior = dict(man=P[:10].sum(), zonal=P[z])
        self.prior.update({n: P[s] for s, n in extra})
        self.prior = {k: v / sum(self.prior.values()) for k, v in self.prior.items()}

    def loglik(self, feats, idx, phases):
        """Log-likelihood per frame (used on the held-out matches)."""
        ll, n = 0.0, 0
        for batch in self.batches(idx, phases):
            _, _, l, lengths, _ = self.posteriors(feats, idx, batch)
            ll += l.sum()
            n += lengths.sum()
        return ll / n

    def occupancies_from(self, gamma, feats, idx, batch):
        """One row per (phase, defender): the posterior share of frames in each state
        type, the share of frames bypassed and the man share in unbypassed frames."""
        rows = []
        for i, p in enumerate(batch):
            T = idx["T"].iat[p]
            g = gamma[i * 10 : (i + 1) * 10, :T]  # [j, T, S]
            D, _, _, _, _, _, Bl, _ = phase_arrays(feats, idx, p)
            man = g[:, :, :10].sum(-1)  # [j, T], summed over the ten attackers
            byp = bypassed(D, Bl).T
            man_unbypassed = (man * ~byp).sum(1) / np.maximum((~byp).sum(1), 1)
            for j in range(10):
                rows.append(
                    dict(
                        phase=p,
                        sample_id=idx.sample_id.iat[p],
                        defender=j,
                        T=T,
                        man=man[j].mean(),
                        zonal=g[j, :, self.zonal].mean(),
                        press=g[j, :, self.press].mean(),
                        recovery=g[j, :, self.recovery].mean(),
                        roam=g[j, :, self.roam].mean(),
                        bypassed=byp[j].mean(),
                        man_unbypassed=man_unbypassed[j],
                    )
                )
        return rows

    def occupancies(self, feats, idx, phases):
        rows = []
        for batch in self.batches(idx, phases):
            gamma, _, _, _, _ = self.posteriors(feats, idx, batch)
            rows += self.occupancies_from(gamma, feats, idx, batch)
        return pd.DataFrame(rows)

    def save(self, path):
        d = dict(
            trans=self.trans,
            prior=self.prior,
            **{k: getattr(self, k).tolist() for k in self.PARAMS},
        )
        json.dump(d, open(path, "w"), indent=1)
        np.save(str(path).replace(".json", "_slots.npy"), self.slots)

    def load(self, path, slots=True):
        d = json.load(open(path))
        for k in self.PARAMS:
            setattr(self, k, np.array(d[k]))
        self.trans, self.prior = d["trans"], d["prior"]
        if slots:
            self.slots = np.load(str(path).replace(".json", "_slots.npy"))
