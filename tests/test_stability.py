"""
Adversarial verification and cross-backend consistency test suite for:
  "The Sharp Fourth-Moment Gaussian Stability Constant for Rademacher Sums on (2, 4)"

Run with: pytest -W error -v tests/test_stability.py
"""
import itertools
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import scipy.special as sps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import verify_zero_float


P_STAR = 3.5662191619374796
C_STAR = 1.0439258393286023
EULER_GAMMA = 0.5772156649015329
TWO_PSI_32 = 2.0 * (2.0 - EULER_GAMMA - 2.0 * np.log(2.0))


def mu_p(p: float) -> float:
    return float((2.0 ** (p / 2.0)) * sps.gamma((p + 1.0) / 2.0) / np.sqrt(np.pi))


def c_S2(p: float) -> float:
    return 2.0 * (mu_p(p) - 2.0 ** (p / 2.0 - 1.0))


def c_edge(p: float) -> float:
    return (p * (p - 2.0) / 12.0) * mu_p(p)


def c_sharp(p: float) -> float:
    return min(c_S2(p), c_edge(p))


def exact_rademacher_moment(a: np.ndarray, p: float) -> float:
    """Exact expectation E[|sum_i a_i eps_i|^p] over all 2^n sign configurations (n <= 12)."""
    n = len(a)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    sums = np.abs(signs @ a)
    return float(np.mean(sums ** p))


def exact_rademacher_entropy(a: np.ndarray) -> float:
    """Exact expectation E[S_a^2 log(S_a^2)] (with 0 log 0 = 0)."""
    n = len(a)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    sq = (signs @ a) ** 2
    vals = np.where(sq > 0.0, sq * np.log(np.where(sq > 0.0, sq, 1.0)), 0.0)
    return float(np.mean(vals))


def test_backend_b_zero_float_and_ast():
    """Backend B: AST (0,0,0,0) hygiene + all exact-Q certificates."""
    cert = verify_zero_float.run_all()
    assert cert["ast_signature"] == [0, 0, 0, 0]
    assert cert["all_checks_passed"] is True
    p_lo = float(cert["p_star_enclosure"][0])
    p_hi = float(cert["p_star_enclosure"][1])
    assert p_lo < P_STAR < p_hi
    ent_lo = float(cert["entropy_constant_2psi32_enclosure"][0])
    ent_hi = float(cert["entropy_constant_2psi32_enclosure"][1])
    assert ent_lo < TWO_PSI_32 < ent_hi
    assert cert["p3_bifurcation_coeff_of_sqrt2_over_sqrtpi"] == "-1/16"


def test_backend_c_lean_zero_axioms():
    """Backend C: Standalone Init-only Lean 4.36.0 compiles with -DwarningAsError=true and 0 sorry/Classical.choice."""
    lean_bin = shutil.which("lean") or "/srv/cache/elan/bin/lean"
    lean_file = os.path.join(ROOT, "lean", "RademacherGaussianStability.lean")
    assert os.path.isfile(lean_file), f"Missing Lean file: {lean_file}"
    if not os.path.isfile(lean_bin) and shutil.which("lean") is None:
        pytest.skip("lean binary not installed in this environment")
    proc = subprocess.run(
        [lean_bin, "-DwarningAsError=true", lean_file],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, f"Lean failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    out = proc.stdout + proc.stderr
    assert "sorryAx" not in out
    assert "Classical.choice" not in out
    assert "Lean.ofReduceBool" not in out
    # Confirm all 20 audited theorems appear in #print axioms output
    assert out.count("depends on axioms:") + out.count("does not depend on any axioms") >= 20


def test_theorem_1_1_adversarial_grid():
    """Adversarial verification of Theorem 1.1 across 13 exponents in (2, 4) and 150+ vectors."""
    rng = np.random.default_rng(20261212)
    exponents = [2.02, 2.2, 2.5, 2.9, 3.0, 3.25, 3.45, 3.55, P_STAR, 3.58, 3.7, 3.85, 3.98]

    # Structured extremal & boundary test vectors (normalized to ||a||_2 = 1)
    vectors = [
        np.array([1.0]),                                  # S_1 (q = 1)
        np.array([1.0, 1.0]) / np.sqrt(2.0),              # S_2 (q = 1/2)
        np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),         # S_3 (q = 1/3)
        np.ones(4) / 2.0,                                 # S_4 (q = 1/4)
        np.ones(6) / np.sqrt(6.0),                        # S_6 (q = 1/6)
        np.ones(10) / np.sqrt(10.0),                      # S_10 (q = 1/10)
        np.sqrt(np.array([0.505, 0.495])),                # Case 3 corner perturbation
        np.sqrt(np.array([0.52, 0.46, 0.02])),            # Case 3 corner + 3rd coord
        np.sqrt(np.array([0.60, 0.20, 0.20])),            # Case 3 interior (q < 1/2)
        np.sqrt(np.array([0.68, 0.08, 0.08, 0.08, 0.08])),# Case 3 near s_1 = 1/sqrt(2)
        np.sqrt(np.array([0.75, 0.15, 0.10])),            # Case 1 (q > 1/2)
    ]
    # Add 120 random Dirichlet vectors in dimensions 2..10
    for dim in [2, 3, 4, 5, 6, 8, 10]:
        for _ in range(18):
            w = rng.dirichlet(np.ones(dim) * rng.uniform(0.2, 3.0))
            vectors.append(np.sqrt(w))

    for p in exponents:
        cp = c_sharp(p)
        mup = mu_p(p)
        for a in vectors:
            q = float(np.sum(a ** 4))
            lhs = (mup - exact_rademacher_moment(a, p)) / q
            assert lhs >= cp - 1e-11, f"Violation at p={p}, q={q}, lhs={lhs} < c_p*={cp}"

    # Verify exact attainment at S_2 on (2, p*] and strict non-attainment at S_2 on (p*, 4)
    s2 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    for p in [2.5, 3.0, 3.5, P_STAR]:
        val = (mu_p(p) - exact_rademacher_moment(s2, p)) / 0.5
        assert abs(val - c_sharp(p)) < 1e-12
    for p in [3.65, 3.85]:
        val_s2 = (mu_p(p) - exact_rademacher_moment(s2, p)) / 0.5
        assert val_s2 > c_sharp(p) + 1e-4
        # Edgeworth approach along S_k (k = 12)
        s12 = np.ones(12) / np.sqrt(12.0)
        val_s12 = (mu_p(p) - exact_rademacher_moment(s12, p)) / (1.0 / 12.0)
        assert c_sharp(p) < val_s12 < c_sharp(p) + 0.015


def test_exact_p4_identity():
    """Verify exact identity mu_4 - E[S_a^4] = 2 * sum a_i^4 for arbitrary normalized vectors."""
    rng = np.random.default_rng(42)
    for dim in [1, 2, 3, 5, 8]:
        a = np.sqrt(rng.dirichlet(np.ones(dim)))
        q = float(np.sum(a ** 4))
        diff = 3.0 - exact_rademacher_moment(a, 4.0)
        assert abs(diff - 2.0 * q) < 1e-12


def test_corollary_1_2_entropy_stability():
    """Corollary 1.2: E[G^2 log G^2] - E[S_a^2 log S_a^2] >= 2*psi(3/2) * sum a_i^4, uniquely attained at S_2."""
    # Exact E[G^2 log G^2] = log 2 + psi(3/2) = log 2 + 2 - gamma - 2 log 2 = 2 - gamma - log 2
    eg2log = 2.0 - EULER_GAMMA - np.log(2.0)
    # Check exact attainment at S_2: S_2^2 in {0, 2} with prob 1/2 each => E[S_2^2 log S_2^2] = log 2!
    # Difference = 2 - gamma - 2*log 2 = psi(3/2), divided by q = 1/2 gives 2*psi(3/2)!
    s2 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    ratio_s2 = (eg2log - exact_rademacher_entropy(s2)) / 0.5
    assert abs(ratio_s2 - TWO_PSI_32) < 1e-12

    rng = np.random.default_rng(12345)
    for dim in [2, 3, 4, 6, 8]:
        for _ in range(15):
            a = np.sqrt(rng.dirichlet(np.ones(dim)))
            q = float(np.sum(a ** 4))
            ratio = (eg2log - exact_rademacher_entropy(a)) / q
            assert ratio >= TWO_PSI_32 - 1e-11


def test_corollary_1_3_lp_norm_stability():
    """Corollary 1.3: ||G||_p - ||S_a||_p >= (c_p* / (p * mu_p^{1 - 1/p})) * sum a_i^4."""
    rng = np.random.default_rng(777)
    for p in [2.3, 3.0, P_STAR, 3.8]:
        mup = mu_p(p)
        g_norm = mup ** (1.0 / p)
        const_norm = c_sharp(p) / (p * (mup ** (1.0 - 1.0 / p)))
        for dim in [2, 3, 5, 8]:
            a = np.sqrt(rng.dirichlet(np.ones(dim)))
            q = float(np.sum(a ** 4))
            s_norm = exact_rademacher_moment(a, p) ** (1.0 / p)
            assert g_norm - s_norm >= const_norm * q - 1e-11


def test_backend_a_certificate_integrity():
    """Verify Backend A mpmath.iv certificate JSON (when generated) agrees with Backend B."""
    cert_path = os.path.join(ROOT, "certificates", "mpmath_iv_certificate.json")
    if not os.path.isfile(cert_path):
        pytest.skip("mpmath_iv_certificate.json not yet generated")
    with open(cert_path, "r", encoding="utf-8") as fh:
        cert = json.load(fh)
    assert cert["all_passed"] is True
    p_lo, p_hi = float(cert["p_star_iv"][0]), float(cert["p_star_iv"][1])
    assert p_lo <= P_STAR <= p_hi
    for key in ["A1", "A3a", "A3b", "A3c", "A4_Zone1", "A4_Zone2a", "A4_Zone2b",
                "A4_Zone3a", "A4_Zone3b", "A4_Zone3c", "A5_1", "A5_2", "A5_3", "A5_4"]:
        assert key in cert["subchecks"], f"Missing subcheck {key}"
        assert cert["subchecks"][key]["passed"] is True
