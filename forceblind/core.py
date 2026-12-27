"""Exact rational model of fine-tuning a world model on unrecorded forces.

Inspired by "Fine-Tuning World Models Without Losing Their Sense of
External Forces" (arXiv:2612.38820).  Only the abstract was read; this
module does not reproduce the paper's robot, simulator, or numbers.  It
formalises the smallest exact version of the question:

    delta = u + f + w + eps

where ``u`` is the recorded motor command, ``f`` an external force that
may be absent from the fine-tuning logs, ``w`` a wear drift the
fine-tuning is supposed to learn, ``eps`` zero-mean noise, and ``s`` a
recorded state cue (posture / gait phase) that may reveal ``f``.

A world model is a linear predictor over recorded features.  Detection
of an external force at deployment is the residual ``delta - pred``:
its mean shift per unit force is the *sensitivity*, and thresholding it
gives detection / false-alarm rates.  All probabilities, regressions
(ordinary least squares and ridge), and rates are exact ``Fraction``s.
"""

from fractions import Fraction
from itertools import product

F = Fraction

# Noise: eps in {-1/2, 0, 1/2} with probabilities (1/4, 1/2, 1/4).
EPS = ((F(-1, 2), F(1, 4)), (F(0), F(1, 2)), (F(1, 2), F(1, 4)))
TUG = F(2)          # external force magnitude when present
TAU = F(3, 4)       # residual detection threshold


def types(q, p0, p1, wear=F(0), u_response=F(0)):
    """Enumerate (probability, u, s, f, eps, delta) for one step.

    ``q``    -- fraction of steps with an unrecorded tug ``f = TUG``.
    ``p0``   -- P(cue s=1 | no tug); ``p1`` -- P(s=1 | tug).
    ``wear`` -- constant drift ``w`` added to every step.
    ``u_response`` -- controller compensation: recorded command is
        ``u = u0 - u_response * f`` so the command itself reveals f.
    """
    out = []
    for u0 in (F(-1), F(1)):
        for f, pf in ((F(0), 1 - q), (TUG, q)):
            if pf == 0:
                continue
            p_s1 = p1 if f else p0
            for s, ps in ((F(0), 1 - p_s1), (F(1), p_s1)):
                if ps == 0:
                    continue
                u = u0 - u_response * f
                for eps, pe in EPS:
                    prob = F(1, 2) * pf * ps * pe
                    out.append((prob, u, s, f, eps, u + f + wear + eps))
    return out


def solve(matrix, rhs):
    """Exact minimum-norm solution of a small Fraction system.

    Singular designs arise naturally here (a cue that never fires on
    clean walks, a recorded force collinear with a perfect cue); the
    minimum-norm solution is the ridge limit and is computed exactly
    via RREF plus a small quadratic minimisation over free variables.
    """
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    pivot_cols = []
    r = 0
    for col in range(n):
        piv = next((i for i in range(r, n) if aug[i][col] != 0), None)
        if piv is None:
            continue
        aug[r], aug[piv] = aug[piv], aug[r]
        d = aug[r][col]
        aug[r] = [x / d for x in aug[r]]
        for i in range(n):
            if i != r and aug[i][col] != 0:
                factor = aug[i][col]
                aug[i] = [a - factor * b for a, b in zip(aug[i], aug[r])]
        pivot_cols.append(col)
        r += 1
        if r == n:
            break
    free_cols = [c for c in range(n) if c not in pivot_cols]
    # x = a + B t over free variables t.
    a = [F(0)] * n
    B = [[F(0)] * len(free_cols) for _ in range(n)]
    for i, col in enumerate(pivot_cols):
        a[col] = aug[i][n]
        for j, fc in enumerate(free_cols):
            B[col][j] = -aug[i][fc]
    for j, fc in enumerate(free_cols):
        B[fc][j] = F(1)
    if not free_cols:
        return a
    k = len(free_cols)
    gram = [[sum(B[row][i] * B[row][j] for row in range(n))
             for j in range(k)] for i in range(k)]
    rhs2 = [-sum(B[row][i] * a[row] for row in range(n))
            for i in range(k)]
    t = solve(gram, rhs2)
    return [a[row] + sum(B[row][j] * t[j] for j in range(k))
            for row in range(n)]


def regress(rows, features, ridge=F(0), penalise=None):
    """Exact (ridge) regression of delta on ``features(row)``.

    ``rows`` are ``types`` tuples extended by the caller if a policy
    needs extra columns.  ``penalise`` is a per-coefficient 0/1 mask;
    by default every coefficient except a trailing intercept is
    penalised.  Returns the coefficient list.
    """
    xs = [features(r) for r in rows]
    k = len(xs[0])
    if penalise is None:
        penalise = [1] * (k - 1) + [0]
    gram = [[sum(r[0] * x[i] * x[j] for r, x in zip(rows, xs))
             + (ridge if i == j and penalise[i] else F(0))
             for j in range(k)] for i in range(k)]
    rhs = [sum(r[0] * x[i] * r[5] for r, x in zip(rows, xs))
           for i in range(k)]
    return solve(gram, rhs)


def predict(coef, features, row):
    return sum(c * x for c, x in zip(coef, features(row)))


def mse(rows, coef, features):
    return sum(r[0] * (r[5] - predict(coef, features, r)) ** 2
               for r in rows)


def residual_moments(rows, coef, features):
    """(mean residual | f=0, mean residual | f=TUG) under ``rows``.

    Rows must contain both force levels with positive probability.
    """
    sums = {F(0): F(0), TUG: F(0)}
    mass = {F(0): F(0), TUG: F(0)}
    for r in rows:
        res = r[5] - predict(coef, features, r)
        sums[r[3]] += r[0] * res
        mass[r[3]] += r[0]
    return sums[F(0)] / mass[F(0)], sums[TUG] / mass[TUG]


def sensitivity(rows, coef, features):
    """Mean residual shift per unit external force (1 = fully sensed)."""
    m0, m1 = residual_moments(rows, coef, features)
    return (m1 - m0) / TUG


def detection(rows, coef, features, tau=TAU):
    """(detection rate | tug, false-alarm rate | no tug) at ``tau``."""
    hit = {F(0): F(0), TUG: F(0)}
    mass = {F(0): F(0), TUG: F(0)}
    for r in rows:
        res = r[5] - predict(coef, features, r)
        mass[r[3]] += r[0]
        if abs(res) > tau:
            hit[r[3]] += r[0]
    return hit[TUG] / mass[TUG], hit[F(0)] / mass[F(0)]


# ---------------------------------------------------------------- policies
# Feature maps over a row (prob, u, s, f, eps, delta[, g]).

def feat_us(r):
    return [r[1], r[2], F(1)]


def feat_u(r):
    return [r[1], F(1)]


def feat_usf(r):
    # r[6] is the recorded-force input (zero at deployment);
    # r[3] stays the true force label for scoring.
    return [r[1], r[2], r[6] if len(r) > 6 else r[3], F(1)]


def feat_usg(r):
    return [r[1], r[2], r[6], F(1)]


def with_estimate(rows, noise_var=F(0)):
    """Append the original model's force estimate ``g`` to each row.

    The original model is calibrated for wear, so its residual force
    estimate isolates the force: ``g = f + eps``.  ``noise_var`` adds an
    independent estimation error eta in {-a, 0, a} chosen so that
    Var(eta) = noise_var with a = sqrt(2*noise_var); only values with
    rational ``a`` are used (0, 1/8 -> a=1/2, 1/2 -> a=1, 2 -> a=2).
    The estimate shares the step noise eps, as a residual would.
    """
    a = {F(0): F(0), F(1, 8): F(1, 2), F(1, 2): F(1), F(2): F(2)}[noise_var]
    out = []
    for prob, u, s, f, eps, delta in rows:
        for eta, pe in ((F(0), F(1)),) if a == 0 else (
                (-a, F(1, 4)), (F(0), F(1, 2)), (a, F(1, 4))):
            out.append((prob * pe, u, s, f, eps, delta,
                        f + eps + eta))
    return out


def zero_estimate(rows):
    """Deployment rows for the estimate-as-input policy: g := 0."""
    return [r[:6] + (F(0),) for r in rows]


def policy(name, q=F(1, 2), p0=F(0), p1=F(1), wear=F(0),
           ridge=F(0), est_noise=F(0), u_response=F(0)):
    """Train one policy; return (coef, features, deploy_rows_fn).

    ``deploy_rows_fn(q, p0, p1, wear, u_response)`` builds deployment
    rows in the shape the policy's features expect.
    """
    train = types(q, p0, p1, wear, u_response)

    def plain(qq, pp0, pp1, ww, ur=F(0)):
        return types(qq, pp0, pp1, ww, ur)

    if name == "original":
        return [F(1), F(0), F(0)], feat_us, plain
    if name == "naive":
        # Ridge penalises only the cue coefficient beta.
        return (regress(train, feat_us, ridge, penalise=[0, 1, 0]),
                feat_us, plain)
    if name == "clean":
        clean = types(F(0), p0, p1, wear, u_response)
        return regress(clean, feat_us), feat_us, plain
    if name == "no_cue":
        return regress(train, feat_u), feat_u, plain
    if name == "oracle_force":
        coef = regress([r + (r[3],) for r in train], feat_usf)

        def deploy_oracle(qq, pp0, pp1, ww, ur=F(0)):
            # Force is recorded in training logs only; at deployment
            # the recorded-force input is absent (set to zero).
            return [r + (F(0),)
                    for r in types(qq, pp0, pp1, ww, ur)]
        return coef, feat_usf, deploy_oracle
    if name == "estimate_input":
        rows = with_estimate(train, est_noise)
        coef = regress(rows, feat_usg)

        def deploy(qq, pp0, pp1, ww, ur=F(0)):
            return zero_estimate(
                with_estimate(types(qq, pp0, pp1, ww, ur)))
        return coef, feat_usg, deploy
    raise ValueError(name)


def evaluate(name, train_q=F(1, 2), p0=F(0), p1=F(1), wear=F(0),
             deploy_wear=None, ridge=F(0), est_noise=F(0),
             u_response=F(0)):
    """Train ``name`` and score it on contaminated + deployment rows."""
    if deploy_wear is None:
        deploy_wear = wear
    coef, features, deploy = policy(
        name, train_q, p0, p1, wear, ridge, est_noise, u_response)
    if name == "estimate_input":
        train_rows = with_estimate(
            types(train_q, p0, p1, wear, u_response), est_noise)
    elif name == "oracle_force":
        train_rows = [r + (r[3],) for r in
                      types(train_q, p0, p1, wear, u_response)]
    else:
        train_rows = types(train_q, p0, p1, wear, u_response)
    # Prediction error as the usual fine-tuning check sees it: on the
    # (contaminated) training distribution, with training inputs.
    train_mse = mse(train_rows, coef, features)
    dep = deploy(F(1, 2), p0, p1, deploy_wear, u_response)
    det, fa = detection(dep, coef, features)
    return {
        "coef": coef,
        "train_mse": train_mse,
        "sensitivity": sensitivity(dep, coef, features),
        "detection": det,
        "false_alarm": fa,
        "deploy_mse": mse(dep, coef, features),
    }


# ------------------------------------------------------- optimizer dynamics

def gd_beta(q, p0, p1, steps, lr=F(1)):
    """Gradient descent on the cue coefficient beta from 0.

    With u independent and alpha/intercept at their optima, the loss
    in beta is quadratic with curvature Var(s); GD multiplies the gap
    to the OLS beta by (1 - lr*Var(s)) each step.  Exact.
    """
    rows = types(q, p0, p1)
    coef = regress(rows, feat_us)
    beta_star = coef[1]
    mean_s = sum(r[0] * r[2] for r in rows)
    var_s = sum(r[0] * (r[2] - mean_s) ** 2 for r in rows)
    return beta_star * (1 - (1 - lr * var_s) ** steps), beta_star, var_s


def sign_beta(q, p0, p1, steps, step=F(1, 4)):
    """Sign / Adam-like normalised updates: beta moves ``step`` per
    step toward the OLS beta regardless of how rare the cue is."""
    rows = types(q, p0, p1)
    beta_star = regress(rows, feat_us)[1]
    moved = step * steps
    if beta_star >= 0:
        return min(moved, beta_star), beta_star
    return max(-moved, beta_star), beta_star


# --------------------------------------------------------- momentum observer

def observer(kappa, horizon):
    """Classical momentum observer on the original model's residual.

    f_hat_t = (1-kappa) f_hat_{t-1} + kappa * r_t.  For a step tug of
    size F lasting ``horizon`` steps, f_hat reaches
    F * (1 - (1-kappa)**horizon); crossing TAU needs
    F >= TAU / (1 - (1-kappa)**horizon).  Steady-state noise variance
    is kappa/(2-kappa) * Var(eps).  Returns (response fraction,
    minimum detectable tug, noise variance).
    """
    response = 1 - (1 - kappa) ** horizon
    var_eps = sum(p * e * e for e, p in EPS)
    return response, TAU / response, kappa / (2 - kappa) * var_eps


# ------------------------------------------------------------- data curation

def curation_frontier(budget=12):
    """Enumerate fine-tuning batch compositions (naive model).

    Each of ``budget`` batches is one of: old clean walk (no tug, wear
    0 -- collected before the joints wore), recent contaminated walk
    (wear 1/2, tug present but unrecorded, perfect cue), or recent
    sensor walk (wear 1/2, tug recorded with a force sensor and
    subtracted from the log before training).  At least half the
    batches must be recent, or the wear is never learned.  Deployment
    wear is 1/2.  Returns every composition with sensitivity,
    detection, false alarm, and deployment MSE.
    """
    wear = F(1, 2)
    results = []
    for n_sensor in range(budget + 1):
        for n_contam in range(budget + 1 - n_sensor):
            n_clean = budget - n_sensor - n_contam
            if n_contam + n_sensor < budget // 2:
                continue
            specs = []
            if n_clean:
                specs.append((F(n_clean, budget), F(0), F(0), F(0),
                              False))
            if n_contam:
                specs.append((F(n_contam, budget), TUG, F(1), wear,
                              False))
            if n_sensor:
                specs.append((F(n_sensor, budget), TUG, F(1), wear,
                              True))
            rows = []
            for mass, f, s_cue, w, corrected in specs:
                for u0 in (F(-1), F(1)):
                    for eps, pe in EPS:
                        delta = u0 + w + eps if corrected \
                            else u0 + f + w + eps
                        rows.append((mass * F(1, 2) * pe, u0, s_cue, f,
                                     eps, delta))
            coef = regress(rows, feat_us)
            dep = types(F(1, 2), F(0), F(1), wear)
            det, fa = detection(dep, coef, feat_us)
            results.append({
                "clean": n_clean, "contam": n_contam,
                "sensor": n_sensor, "coef": coef,
                "sensitivity": sensitivity(dep, coef, feat_us),
                "detection": det, "false_alarm": fa,
                "deploy_mse": mse(dep, coef, feat_us),
            })
    return results


def census():
    """Grid over contamination, cue strength, and wear.

    Returns counts of cells where naive fine-tuning improves training
    MSE over the original model while sensitivity collapses, etc.
    """
    cells = []
    for q in (F(1, 50), F(1, 20), F(1, 10), F(1, 4), F(1, 2)):
        for p0, p1 in ((F(0), F(1)), (F(1, 4), F(3, 4)),
                       (F(3, 8), F(5, 8)), (F(1, 2), F(1, 2))):
            for wear in (F(0), F(1, 2)):
                orig = evaluate("original", q, p0, p1, wear)
                naive = evaluate("naive", q, p0, p1, wear)
                est = evaluate("estimate_input", q, p0, p1, wear)
                cells.append({
                    "q": q, "p0": p0, "p1": p1, "wear": wear,
                    "mse_improves": naive["train_mse"] < orig["train_mse"],
                    "sens_naive": naive["sensitivity"],
                    "sens_est": est["sensitivity"],
                    "det_naive": naive["detection"],
                    "det_est": est["detection"],
                })
    return cells
