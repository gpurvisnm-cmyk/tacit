"""Small-sample statistics for binary outcomes stratified by task.

Implemented directly (about 40 lines) rather than pulling in statsmodels.
"""
import math

from scipy import stats


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def cmh(strata):
    """Cochran–Mantel–Haenszel test and MH risk difference.

    strata: list of (k1, n1, k0, n0), events and totals in the two groups.
    Returns chi2 (no continuity correction), p, pooled risk difference
    (group 1 minus group 0) and its 95% CI using the Sato (1989) variance.
    """
    num = var = 0.0
    rd_num = w_sum = 0.0
    sato_p = sato_q = 0.0
    for k1, n1, k0, n0 in strata:
        n = n1 + n0
        if n1 == 0 or n0 == 0:
            continue
        m1 = k1 + k0
        num += k1 - n1 * m1 / n
        if n > 1:
            var += n1 * n0 * m1 * (n - m1) / (n * n * (n - 1))
        w = n1 * n0 / n
        rd_num += (k1 * n0 - k0 * n1) / n
        w_sum += w
        sato_p += (n1 * n1 * k0 - n0 * n0 * k1 + n1 * n0 * (n0 - n1) / 2) / (n * n)
        sato_q += (k1 * (n0 - k0) + k0 * (n1 - k1)) / (2 * n)
    chi2 = num * num / var if var > 0 else float("nan")
    p = stats.chi2.sf(chi2, 1) if var > 0 else float("nan")
    rd = rd_num / w_sum
    se = math.sqrt(max(0.0, rd * sato_p + sato_q)) / w_sum
    return {"chi2": chi2, "p": p, "rd": rd, "rd_lo": rd - 1.959964 * se, "rd_hi": rd + 1.959964 * se}


def fisher(k1, n1, k0, n0):
    return stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]]).pvalue
