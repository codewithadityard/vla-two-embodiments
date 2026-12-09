"""Post-hoc modality check: do a task's demo hand paths follow one route or several? (docs/modality_check_plan.md)

Demos are matched by normalized arc length (path travelled / total path), so speed differences and pauses do not
move a demo along the path. At each matched point, 1- and 2-component Gaussian mixtures (full covariance) are
fitted to the hand positions and compared with BIC.
"""
import numpy as np


# ---------- alignment ----------

def arc_length_resample(path, s_points):
    """Positions of a [T, D] path at normalized arc lengths s_points (0..1), linearly interpolated.

    Also returns, for each s, the index of the first frame whose arc length is >= s (used to pick actions).
    """
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(step)] / step.sum()
    moving = np.r_[True, step > 0]  # frames that did not move repeat an s value; np.interp needs increasing xp
    pos = np.stack([np.interp(s_points, s[moving], path[moving, d]) for d in range(path.shape[1])], axis=1)
    first = np.minimum(np.searchsorted(s, s_points, side="left"), len(path) - 1)
    return pos, first


# ---------- Gaussian mixtures (full covariance) ----------

def _log_gauss(x, mu, cov):
    """log N(x | mu, cov) for each row of x."""
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, (x - mu).T)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(chol)).sum() - 0.5 * x.shape[1] * np.log(2 * np.pi)


def _logsumexp(a):
    m = a.max(1, keepdims=True)
    return m[:, 0] + np.log(np.exp(a - m).sum(1))


def fit_gmm1(x, reg):
    """One Gaussian: closed form. Returns its total log-likelihood."""
    mu = x.mean(0)
    cov = np.cov(x.T, bias=True) + reg * np.eye(x.shape[1])
    return _log_gauss(x, mu, cov).sum()


def fit_gmm2(x, rng, reg, restarts, max_iter, tol):
    """Two Gaussians by EM; k-means++ style starts; the restart with the best log-likelihood is kept."""
    n, d = x.shape
    best = None
    for _ in range(restarts):
        c0 = x[rng.integers(n)]
        d2 = ((x - c0) ** 2).sum(1)
        c1 = x[rng.choice(n, p=d2 / d2.sum())]  # second centre: probability ~ squared distance to the first
        nearer_c1 = ((x - c1) ** 2).sum(1) < d2
        resp = np.stack([~nearer_c1, nearer_c1], 1).astype(float)
        prev, degenerate = -np.inf, False
        for _ in range(max_iter):
            nk = resp.sum(0)
            if nk.min() < 1e-9:  # a component lost all its points: drop this start
                degenerate = True
                break
            w = nk / n
            mu = resp.T @ x / nk[:, None]
            cov = [(resp[:, k, None] * (x - mu[k])).T @ (x - mu[k]) / nk[k] + reg * np.eye(d) for k in range(2)]
            logp = np.stack([np.log(w[k]) + _log_gauss(x, mu[k], cov[k]) for k in range(2)], 1)
            ll = _logsumexp(logp)
            resp = np.exp(logp - ll[:, None])
            if ll.mean() - prev < tol:
                break
            prev = ll.mean()
        if degenerate:
            continue
        if best is None or ll.sum() > best["loglik"]:
            best = {"loglik": ll.sum(), "w": w, "mu": mu, "cov": cov, "label": resp.argmax(1)}
    return best


def bic(loglik, n_params, n):
    return -2 * loglik + n_params * np.log(n)


def ashman_d(mu, cov):
    """Ashman's D along the line joining the two centres: sqrt(2)|mu1 - mu0| / sqrt(s0^2 + s1^2)."""
    diff = mu[1] - mu[0]
    u = diff / np.linalg.norm(diff)
    return np.sqrt(2) * np.linalg.norm(diff) / np.sqrt(u @ cov[0] @ u + u @ cov[1] @ u)


def point_stats(x, rng, gmm_cfg):
    """BIC of 1 vs 2 components, centre distance, smaller cluster's share and D for points x [n, d]."""
    n, d = x.shape
    p1 = d + d * (d + 1) // 2          # mean + full covariance
    p2 = 2 * p1 + 1                    # two of those + one free weight
    g2 = fit_gmm2(x, rng, gmm_cfg["reg"], gmm_cfg["restarts"], gmm_cfg["max_iter"], gmm_cfg["tol"])
    return {
        "bic1": bic(fit_gmm1(x, gmm_cfg["reg"]), p1, n),
        "bic2": bic(g2["loglik"], p2, n),
        "dist": float(np.linalg.norm(g2["mu"][1] - g2["mu"][0])),
        "min_frac": float(np.bincount(g2["label"], minlength=2).min() / n),
        "D": float(ashman_d(g2["mu"], g2["cov"])),
        "label": g2["label"].tolist(),  # cluster of each demo (for figures)
    }


# ---------- the pre-registered rule ----------

def is_split(st, min_dist, min_frac, min_d=None):
    """Conditions 1-3 (BIC, distance, share); condition 4 (Ashman's D) only if min_d is given."""
    ok = st["bic2"] < st["bic1"] and st["dist"] > min_dist and st["min_frac"] >= min_frac
    return ok and (min_d is None or st["D"] > min_d)


def longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def task_stats(paths, s_points, rng, gmm_cfg):
    """Per matched point: stats of the hand positions of all demos ([T_i, 3] paths)."""
    pos = np.stack([arc_length_resample(p, s_points)[0] for p in paths], 1)  # [K, n_demos, 3]
    return [point_stats(pos[k], rng, gmm_cfg) for k in range(len(s_points))]


def verdict(stats, rule, min_dist=None, use_d=True):
    """MULTIMODAL if at least rule['min_run'] consecutive points are split; also returns the longest run."""
    flags = [is_split(st, rule["min_dist"] if min_dist is None else min_dist, rule["min_frac"],
                      rule["min_d"] if use_d else None) for st in stats]
    run = longest_run(flags)
    return ("MULTIMODAL" if run >= rule["min_run"] else "UNIMODAL"), run, flags


# ---------- synthetic demos for the sanity test (cm) ----------

def synthetic_demos(kind, n, rng, frac_left=0.5):
    """kind: 'two_routes' (S1), 'one_route_speeds' (S2) or 'one_route_offset' (S3). Returns a list of [T, 3]."""
    demos = []
    for i in range(n):
        T = int(rng.integers(100, 201))
        u = np.linspace(0, 1, T) ** rng.uniform(0.7, 1.4)          # per-demo time warp: speed varies along the path
        if kind == "one_route_speeds" and i < n // 2:              # half the demos pause for 30 % of their frames
            hold = int(0.3 * T)
            u = np.r_[u[u < 0.1], np.full(hold, 0.1), u[u >= 0.1]]
            u = u[np.linspace(0, len(u) - 1, T).astype(int)]
        side = (1 if i < round(frac_left * n) else -1) if kind == "two_routes" else 1
        y = side * 7.5 * np.sin(np.pi * u)                         # two routes: 15 cm apart at mid-path
        if kind == "one_route_offset":
            y = y + rng.uniform(-6, 6)                             # one route, wide continuous sideways offset
        path = np.stack([40 * u, y, 10 * np.sin(np.pi * u)], 1)
        # smooth per-demo deviation, about 1 cm std per axis, plus 0.1 mm per-frame jitter
        phase, amp = rng.uniform(0, 2 * np.pi, (3, 3)), rng.normal(0, 1 / np.sqrt(1.5), (3, 3))
        freq = np.arange(1, 4)
        path += (amp[:, :, None] * np.sin(freq[None, :, None] * np.pi * u + phase[:, :, None])).sum(1).T
        path += rng.normal(0, 0.01, path.shape)
        demos.append(path)
    return demos


# ---------- route check without progress alignment (task 5; post-hoc, added after seeing the data) ----------

def mean_path(paths, n_points):
    """Mean of the paths after arc-length resampling at n_points evenly spaced s values."""
    s = np.linspace(0, 1, n_points)
    return np.mean([arc_length_resample(p, s)[0] for p in paths], 0)


def segment(path, s0, s1):
    """The frames of a path whose normalized arc length lies in [s0, s1]."""
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(step)] / step.sum()
    return path[(s >= s0) & (s <= s1)]


def nearest_on_route(points, route):
    """Distance from each point to the nearest route point, and that route point's progress (0..1)."""
    d = np.linalg.norm(points[:, None] - route[None], axis=2)
    return d.min(1), d.argmin(1) / (len(route) - 1)


def route_check(paths, labels, s0, s1, max_dist, n_route):
    """Score each demo by its median distance to the larger cluster's mean route (leave-one-out for that cluster).

    ALIGNMENT ARTIFACT if the smaller cluster's median score is <= max_dist, else TWO ROUTES.
    """
    labels = np.asarray(labels)
    small = int(np.bincount(labels, minlength=2).argmin())
    big = [j for j in range(len(paths)) if labels[j] != small]
    scores = []
    for i, p in enumerate(paths):
        route = mean_path([paths[j] for j in big if j != i], n_route)
        scores.append(float(np.median(nearest_on_route(segment(p, s0, s1), route)[0])))
    scores = np.array(scores)
    small_median = float(np.median(scores[labels == small]))
    verdict = "ALIGNMENT ARTIFACT" if small_median <= max_dist else "TWO ROUTES"
    return {"verdict": verdict, "scores": scores, "small": small, "small_median": small_median}
