"""
bayes.py - The Bayesian quantities the UI shows, read off the AI's models.

1. Action model (opponent_model/opponent_model.py): in each betting situation
   your actions are a categorical distribution with a Dirichlet prior of
   `alpha` imaginary observations per action (Laplace smoothing). After seeing
   counts c, the posterior is Dirichlet(c + alpha); the mean of one action's
   probability is (c_a + alpha) / (N + k * alpha) and its marginal is
   Beta(c_a + alpha, N + k * alpha - c_a - alpha), which gives the credible interval.

2. Raise model (opponent_model/raise_honesty.py): P(raise | strong hand) and
   P(raise | weak hand) each have a Beta posterior, updated from showdowns.

3. Card belief (decision_policy/lookahead.py, replay): a distribution over
   your card, uniform at first and reweighted by Bayes' rule after each of
   your actions: P(card | action) is proportional to P(action | card) P(card).

No SciPy: Beta quantiles and densities are computed on a fine grid.
"""
import math

import numpy as np

from decision_policy.lookahead import replay

GRID = (np.arange(4000) + 0.5) / 4000
ACTION_ORDER = ("fold", "passive", "raise")


def _log_beta_pdf(x, a, b):
    return ((a - 1) * np.log(x) + (b - 1) * np.log1p(-x)
            - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)))


def beta_interval(a, b, level=0.9):
    """Central credible interval of Beta(a, b)."""
    logp = _log_beta_pdf(GRID, a, b)
    p = np.exp(logp - logp.max())
    cdf = np.cumsum(p) / p.sum()
    tail = (1 - level) / 2
    lo = GRID[min(np.searchsorted(cdf, tail), len(GRID) - 1)]
    hi = GRID[min(np.searchsorted(cdf, 1 - tail), len(GRID) - 1)]
    return float(lo), float(hi)


def beta_curve(a, b, n=120):
    """(x, density) points for plotting Beta(a, b), with the spikes at 0 and 1 cut off."""
    x = np.linspace(0.005, 0.995, n)
    y = np.exp(_log_beta_pdf(x, a, b))
    return x, np.minimum(y, 8.0)


# ---------------- small SVG charts (drawn by hand so they size reliably) ----------------
def _svg(width, height, body):
    return (f'<svg viewBox="0 0 {width} {height}" style="display:block;width:100%;height:auto;'
            f'overflow:visible">{body}</svg>')


def svg_posterior_history(series, width=520, height=150):
    """
    series: [(label, color, means, los, his)] over hands 0..n (0 = the prior).
    Lines are posterior means, shaded bands the credible intervals. Bands are drawn first,
    faint with dashed edges, so overlapping intervals stay readable; lines are drawn on top
    from widest to thinnest, so two equal estimates still show both colours.
    """
    left, right, top, bottom = 34, 8, 8, 22
    n = max(len(series[0][2]) - 1, 1)
    w, h = width - left - right, height - top - bottom
    X = lambda i: left + w * i / n
    Y = lambda p: top + h * (1 - p)
    body = []
    for p in (0, 0.5, 1):
        body.append(f'<line x1="{left}" x2="{width - right}" y1="{Y(p):.1f}" y2="{Y(p):.1f}" '
                    f'stroke="#39424d" stroke-width="1"/>'
                    f'<text x="{left - 5}" y="{Y(p) + 4:.1f}" fill="#9aa4ae" font-size="11" '
                    f'text-anchor="end">{p:.0%}</text>')
    step = max(1, round(n / 6))
    for i in range(0, n + 1, step):
        body.append(f'<text x="{X(i):.1f}" y="{height - 6}" fill="#9aa4ae" font-size="11" '
                    f'text-anchor="middle">{i}</text>')
    points = lambda values: " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(values))
    for _, color, means, los, his in series:
        lower = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in reversed(list(enumerate(los))))
        body.append(f'<polygon points="{points(his)} {lower}" fill="{color}" fill-opacity="0.07"/>')
        for edge in (his, los):
            body.append(f'<polyline points="{points(edge)}" fill="none" stroke="{color}" '
                        f'stroke-opacity="0.55" stroke-width="1" stroke-dasharray="4 3"/>')
    widths = [7.0, 3.4, 1.6][:len(series)]
    for (_, color, means, _, _), width_ in zip(series, widths):
        body.append(f'<polyline points="{points(means)}" fill="none" stroke="{color}" '
                    f'stroke-width="{width_}" stroke-linejoin="round" stroke-linecap="round"/>')
        if n <= 30:
            body.extend(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="{width_ / 2 + 1.2:.1f}" fill="{color}"/>'
                        for i, v in enumerate(means))
    return _svg(width, height, "".join(body))


def svg_beta_curves(curves, width=520, height=130):
    """curves: [(label, color, a, b)]; draws each Beta(a, b) density, scaled to a common height."""
    left, right, top, bottom = 8, 8, 6, 22
    w, h = width - left - right, height - top - bottom
    data = [(color, *beta_curve(a, b, n=160)) for _, color, a, b in curves]
    ymax = max(float(y.max()) for _, _, y in data) or 1.0
    X = lambda p: left + w * p
    Y = lambda d: top + h * (1 - d / ymax)
    body = [f'<line x1="{left}" x2="{width - right}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#39424d"/>']
    for p in (0, 0.25, 0.5, 0.75, 1):
        body.append(f'<text x="{X(p):.1f}" y="{height - 6}" fill="#9aa4ae" font-size="11" '
                    f'text-anchor="middle">{p:.0%}</text>')
    for color, x, y in data:
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(x, y))
        body.append(f'<polygon points="{X(x[0]):.1f},{Y(0):.1f} {pts} {X(x[-1]):.1f},{Y(0):.1f}" '
                    f'fill="{color}" fill-opacity="0.22" stroke="{color}" stroke-width="2"/>')
    return _svg(width, height, "".join(body))


def context_posterior(model, context, level=0.9):
    """
    Posterior of your action probabilities in one situation:
    {"fold" | "passive" | "raise": {"action", "count", "prior", "mean", "lo", "hi"}}
    ("passive" is check or call, whichever the situation allows).
    """
    counts = model.action_counts[context]
    alpha, k = model.alpha, len(counts)
    total = sum(counts.values())
    out = {}
    for action, c in counts.items():
        a = c + alpha
        b = total + k * alpha - a
        lo, hi = beta_interval(a, b, level)
        key = "passive" if action in ("call", "check") else action
        out[key] = {"action": action, "count": float(c), "prior": alpha, "mean": a / (a + b),
                    "lo": lo, "hi": hi}
    return out


def honesty_posterior(honesty, level=0.9):
    """Beta posteriors of P(raise | strong) and P(raise | weak), and the trust they give."""
    out = {}
    for key in ("strong", "weak"):
        r, n = honesty.counts[key]
        lo, hi = beta_interval(r, n, level)
        out[key] = {"raises": float(r), "non_raises": float(n), "mean": r / (r + n), "lo": lo, "hi": hi}
    out["trust"] = float(honesty.trust())
    return out


def rank_shares(belief):
    """{card: weight} -> {"J": p, "Q": p, "K": p} (suits do not matter for strength)."""
    shares = {"J": 0.0, "Q": 0.0, "K": 0.0}
    for card, w in (belief or {}).items():
        shares[card[1]] += w
    total = sum(shares.values())
    return {r: (v / total if total else 0.0) for r, v in shares.items()}


def card_belief_steps(record, me, hand, public, estimates, trust):
    """
    How the AI's belief about your card evolved during the hand:
    [(label, {"J": p, "Q": p, "K": p}), ...], starting from the uniform prior and
    adding one step after each of your actions. Uses the look-ahead's own replay(),
    so these are exactly the beliefs its search starts from.
    """
    record = [(int(p), str(a)) for p, a in record]
    _, prior = replay((), me, hand, public, estimates, trust)
    steps = [("before you act", rank_shares(prior))]
    for i, (pid, action) in enumerate(record):
        if pid == me:
            continue
        _, belief = replay(tuple(record[:i + 1]), me, hand, public, estimates, trust)
        if belief:
            steps.append((f"after you {action}", rank_shares(belief)))
    return steps
