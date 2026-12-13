"""Variate transforms. Distribution parameters use rates for exponentials and scales elsewhere."""

import math


def positive(*values):
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values
    ):
        raise ValueError("Expected finite positive parameters.")


def inv_exponential(u, rate):
    if not (0 < u < 1 and 0 < rate < math.inf):
        raise ValueError("Expected 0 < u < 1 and a positive finite rate.")
    return -math.log1p(-u) / rate


def inv_weibull(u, shape, scale):
    if not (0 < u < 1 and 0 < shape < math.inf and 0 < scale < math.inf):
        raise ValueError("Invalid Weibull input.")
    return scale * (-math.log1p(-u)) ** (1 / shape)


def inv_triangular(u, a, b, mode):
    if not (0 < u < 1 and -math.inf < a <= mode <= b < math.inf and a < b):
        raise ValueError("Invalid triangular input.")
    if u < (mode - a) / (b - a):
        return a + math.sqrt(u * (b - a) * (mode - a))
    return b - math.sqrt((1 - u) * (b - a) * (b - mode))


def box_muller(u1, u2):
    if not (0 < u1 < 1 and 0 < u2 < 1):
        raise ValueError("Box–Muller requires two uniforms in (0,1).")
    r, angle = math.sqrt(-2 * math.log(u1)), math.tau * u2
    return r * math.cos(angle), r * math.sin(angle)


def poisson(lam, draw):
    """Knuth's product method in log space, intended for small means."""
    if not 0 <= lam < math.inf:
        raise ValueError("Invalid Poisson mean.")
    total = 0.0
    count = 0
    while total < lam:
        total -= math.log(draw())
        if total < lam:
            count += 1
    return count


def gamma(shape, scale, draw):
    """Marsaglia–Tsang with shape augmentation below one."""
    positive(shape, scale)
    if shape < 1:
        return gamma(1 + shape, scale, draw) * draw() ** (1 / shape)
    d = shape - 1 / 3
    c = 1 / math.sqrt(9 * d)
    while True:
        z, _ = box_muller(draw(), draw())
        v = (1 + c * z) ** 3
        if v > 0 and math.log(draw()) < z**2 / 2 + d * (1 - v + math.log(v)):
            return scale * d * v


def mean_time(dist):
    match dist:
        case {"name": "exponential", "rate": rate}:
            positive(rate)
            return 1 / rate
        case {"name": "weibull", "shape": k, "scale": s}:
            positive(k, s)
            return s * math.gamma(1 + 1 / k)
        case {"name": "gamma", "shape": k, "scale": s}:
            positive(k, s)
            return k * s
        case {"name": "lognormal", "mu": m, "sigma": s}:
            positive(s)
            if math.isfinite(m):
                return math.exp(m + s**2 / 2)
    raise ValueError("Invalid time distribution or missing parameters.")


def sampler(dist, draw):
    positive(mean_time(dist))
    match dist["name"]:
        case "exponential":
            return lambda: inv_exponential(draw(), dist["rate"])
        case "weibull":
            return lambda: inv_weibull(draw(), dist["shape"], dist["scale"])
        case "gamma":
            return lambda: gamma(dist["shape"], dist["scale"], draw)
        case "lognormal":
            return lambda: math.exp(
                dist["mu"] + dist["sigma"] * box_muller(draw(), draw())[0]
            )
