import math

import pytest

from analysis.stats import cmh, wilson


def test_wilson_known_value():
    # Wilson (1927) interval for 5/10, standard textbook value.
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)


def test_cmh_single_stratum_equals_uncorrected_chi2_scaled():
    # With one stratum, the CMH statistic is (n-1)/n times Pearson's chi-square.
    k1, n1, k0, n0 = 8, 10, 2, 10
    n = n1 + n0
    a, b, c, d = k1, n1 - k1, k0, n0 - k0
    pearson = n * (a * d - b * c) ** 2 / ((a + b) * (c + d) * (a + c) * (b + d))
    r = cmh([(k1, n1, k0, n0)])
    assert r["chi2"] == pytest.approx(pearson * (n - 1) / n)
    assert r["rd"] == pytest.approx(0.6)


def test_cmh_risk_difference_ci_covers_and_is_symmetric_for_identical_strata():
    r = cmh([(6, 10, 2, 10)] * 3)
    assert r["rd"] == pytest.approx(0.4)
    assert r["rd_lo"] < 0.4 < r["rd_hi"]
    assert (r["rd_hi"] - 0.4) == pytest.approx(0.4 - r["rd_lo"])
    # Three identical strata: same estimate, roughly sqrt(3) narrower than one.
    one = cmh([(6, 10, 2, 10)])
    assert (one["rd_hi"] - one["rd_lo"]) / (r["rd_hi"] - r["rd_lo"]) == pytest.approx(math.sqrt(3), rel=1e-6)


def test_cmh_no_difference():
    r = cmh([(3, 10, 3, 10), (5, 10, 5, 10)])
    assert r["chi2"] == pytest.approx(0)
    assert r["rd"] == pytest.approx(0)
