# The Sharp Fourth-Moment Gaussian Stability Constant for Rademacher Sums on $(2, 4)$

[![CI](https://github.com/lluiseriksson/rademacher-gaussian-stability-24/actions/workflows/ci.yml/badge.svg)](https://github.com/lluiseriksson/rademacher-gaussian-stability-24/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Complete proof, multi-backend verification suite, and reproducible certificates for:

> **Lluis Eriksson**, *The Sharp Fourth-Moment Gaussian Stability Constant for Rademacher Sums on $(2, 4)$*, AIRR.SCIENCE (December 2026).

## Main Result (Theorem 1.1)

For any normalized Rademacher sum $S_a = \sum_{i=1}^n a_i \varepsilon_i$ ($\|a\|_2 = 1$, $q(a) = \sum_{i=1}^n a_i^4$) and $G \sim \mathcal{N}(0, 1)$ ($\mu_p = \mathbb{E}|G|^p$), across the entire open interval $2 < p < 4$ posed by Jakimiuk (`arXiv:2503.07001`, 2025) and left open by Gao--Qian (`arXiv:2608.17802`, 2026):

$$c_p^* := \inf_{n \ge 1,\; \|a\|_2 = 1} \frac{\mu_p - \mathbb{E}|S_a|^p}{\sum_{i=1}^n a_i^4} = \min\!\left(2\bigl(\mu_p - 2^{p/2-1}\bigr),\; \frac{p(p-2)}{12}\mu_p\right) = \begin{cases} 2(\mu_p - 2^{p/2-1}), & 2 < p \le p_\star, \\ \frac{p(p-2)}{12}\mu_p, & p_\star \le p < 4, \end{cases}$$

where $p_\star = 3.566219161937479575396\ldots \in (2, 4)$ is the unique solution in $(2, 4)$ of $(24 - p(p-2))\Gamma((p+1)/2) = 12\sqrt{\pi}$, with $c_\star = c_{p_\star}^* = 1.043925839328602340475\ldots$.

- **Phase I ($2 < p < p_\star$):** Uniquely attained at $S_2 = (\varepsilon_1 + \varepsilon_2)/\sqrt{2}$.
- **Coexistence Point ($p = p_\star$):** Attained uniquely among finite sums at $S_2$, and simultaneously approached asymptotically as $q(a) \to 0^+$ (Edgeworth limit).
- **Phase II ($p_\star < p < 4$):** Strictly unattained by any finite Rademacher sum; infimum achieved only in the Edgeworth limit $q(a) \to 0^+$.
- **Corollary 1.2 (Sharp Entropy Stability, $p \to 2^+$):** $\mathbb{E}[G^2\log G^2] - \mathbb{E}[S_a^2\log S_a^2] \ge 2\psi(3/2)\sum_{i=1}^n a_i^4 = 2(2-\gamma-2\ln 2)\sum_{i=1}^n a_i^4$, uniquely attained at $S_2$.
- **Corollary 1.3 ($L^p$-Norm Stability):** $\|G\|_p - \|S_a\|_p \ge \frac{c_p^*}{p \mu_p^{1-1/p}} q(a)$, asymptotically sharp on $[p_\star, 4)$.
- **Proposition 1.4 (Exact $p=3$ Bifurcation):** $H_3(s)/s = c_{\mathrm{edge}}(3) - \frac{\sqrt{2}}{16\sqrt{\pi}} s + O(s^2)$.

## Independent Multi-Backend Verification

| Backend | File | Scope | Command |
| :--- | :--- | :--- | :--- |
| **A (Outward-Rounded Interval)** | `verify_mpmath_iv.py` | Quadrature-free `mpmath.iv` certification of `A1`, `A3a`--`A3c`, `A4` (6 zones), `A5-1`--`A5-4` | `python verify_mpmath_iv.py` |
| **B (Zero-Float Exact $\mathbb{Q}$)** | `verify_zero_float.py` | Pure-stdlib exact rational verifier (`AST=(0,0,0,0)`), certifies $p_\star$, $2\psi(3/2)$, $c_m$, $p=3$ slope | `python verify_zero_float.py` |
| **C (Constructive Lean 4.36.0)** | `lean/RademacherGaussianStability.lean` | Standalone `Init`-only Lean 4.36.0, 20 audited theorems, `0 sorryAx`, `0 Classical.choice`, `0 ofReduceBool` | `lean -DwarningAsError=true lean/RademacherGaussianStability.lean` |
| **Adversarial Tests** | `tests/test_stability.py` | Cross-backend consistency, 13 exponents $\times$ 130+ Rademacher vectors, Corollaries 1.2--1.3 | `pytest -W error -v tests/test_stability.py` |

## Repository Layout

- `paper/main.tex`, `paper/main.pdf` — Complete manuscript and compiled PDF.
- `figures/phase_diagram.pdf`, `figures/phase_diagram.png`, `make_figures.py` — Publication-grade phase diagram and kernel bifurcation plot.
- `verify_mpmath_iv.py`, `certificates/mpmath_iv_certificate.json` — Backend A certifier and certificate.
- `verify_zero_float.py`, `certificates/zero_float_certificate.json` — Backend B zero-float verifier and certificate.
- `lean/RademacherGaussianStability.lean` — Backend C standalone `Init`-only Lean 4.36.0 formalization.
- `tests/test_stability.py` — Adversarial `pytest` test suite.

## License

MIT License — see [LICENSE](LICENSE).
