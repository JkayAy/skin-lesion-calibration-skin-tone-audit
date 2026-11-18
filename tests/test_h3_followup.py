import numpy as np
from scripts.h3_followup import holm, boot_p


def test_holm_matches_reference():
    p = [0.01, 0.04, 0.03, 0.005]
    # reference: sorted 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1 -> max(0.06,0.04)=0.06
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])


def test_boot_p_two_sided():
    d = np.r_[np.full(1990, 1.0), np.full(10, -1.0)]
    assert abs(boot_p(d) - 2 * 11 / 2001) < 1e-12
    assert boot_p(np.zeros(100)) == 1.0
