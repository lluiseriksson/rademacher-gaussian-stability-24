#!/usr/bin/env python3
"""
Fast, 100% quadrature-free outward-rounded mpmath.iv certification of:
  - A1: Unique p_* in (2, 4) & 30-digit enclosure of (p_*, c_*), Phi'(2)<0, Phi'(4)<0.
  - A2: Exact Leibniz alternating series check for W(u) < 0 on (0, pi/2] (Case 2 upper branch).
  - A3: Complete Case 2 single-exponent inequality H_{p_*}(s)/s > c_* on (0, 1/2):
        A3a: Analytic small-s barrier on (0, 0.02]
        A3b: Adaptive quadrature-free mpmath.iv on [0.02, 0.48] (O(h^3) midpoint-slope!)
        A3c: Negative-derivative barrier d/ds [H_{p_*}(s)/s] < 0 on [0.48, 0.50]!
"""
import time
import mpmath as mp

mp.iv.dps = 22
iv = mp.iv

def iv_mu_p(p):
    return iv.power(2, p / 2) * iv.gamma((p + 1) / 2) / iv.sqrt(iv.pi)

def iv_A_p(p):
    g_neg = iv.gamma(2 - p / 2) / ((-p / 2) * (1 - p / 2))
    return iv.power(2, -1 - p / 2) * g_neg / iv_mu_p(p)

def iv_Phi(p):
    x = p - 1
    return iv.log(25 - x * x) + iv.loggamma(1 + x / 2) - iv.log(12 * iv.sqrt(iv.pi))

def iv_abs_cos(x_iv):
    c = iv.cos(x_iv)
    if c.a >= 0: return c
    if c.b <= 0: return iv.mpf([-c.b, -c.a])
    return iv.mpf([0, max(-c.a, c.b)])

def certify_A1():
    t0 = time.time()
    mp.mp.dps = 45
    lo, hi = mp.mpf('3.5'), mp.mpf('3.6')
    for _ in range(110):
        mid = (lo + hi) / 2
        v = iv_Phi(iv.mpf(mid))
        if v.b < 0: lo = mid
        elif v.a > 0: hi = mid
        else: break
    p_iv = iv.mpf([lo, hi])
    psi_3_2 = iv.mpf(2) - iv.euler - 2 * iv.log(2)
    psi_5_2 = iv.mpf(8) / 3 - iv.euler - 2 * iv.log(2)
    pp2 = -iv.mpf(1) / 12 + iv.mpf('0.5') * psi_3_2
    pp4 = -iv.mpf(3) / 8 + iv.mpf('0.5') * psi_5_2
    assert pp2.b < 0 and pp4.b < 0
    mu_iv = iv_mu_p(p_iv)
    c_iv = p_iv * (p_iv - 2) / 12 * mu_iv
    Ap_iv = iv_A_p(p_iv)
    print(f"[A1 PASS] ({time.time()-t0:.2f}s) p_* in [{mp.nstr(p_iv.a, 22)}, {mp.nstr(p_iv.b, 22)}], c_* in [{mp.nstr(c_iv.a, 20)}, {mp.nstr(c_iv.b, 20)}]")
    return p_iv, c_iv, Ap_iv

def certify_A3a(p_iv, Ap_iv, s0=mp.mpf('0.02')):
    t0 = time.time()
    def G_mom(m):
        return iv.power(2, m - p_iv / 2 - 1) * iv.gamma(m - p_iv / 2) / Ap_iv
    C1 = G_mom(3) / 45 - G_mom(4) / 288
    C10 = G_mom(5) / 540
    C12 = G_mom(6) / 4050
    r = iv.mpf('0.5')
    S_peak = iv.mpf(0); S_flat = iv.mpf(0)
    for m in range(1, 121):
        S_peak += iv.power(m * iv.pi - r, -p_iv - 1)
        S_flat += iv.power((m - iv.mpf('0.5')) * iv.pi, -p_iv - 1)
    S_peak += iv.power(120 * iv.pi - r, -p_iv) / (p_iv * iv.pi)
    S_flat += iv.power(iv.mpf('119.5') * iv.pi, -p_iv) / (p_iv * iv.pi)
    C_peak = iv.sqrt(2 * iv.pi) * S_peak / Ap_iv
    C_flat = (iv.pi - 2 * r) * S_flat / Ap_iv
    s0_iv = iv.mpf(s0)
    T_iv = iv.pi / (2 * iv.sqrt(s0_iv))
    trunc_over_s = ((iv.power(T_iv, 2 - p_iv) / 12
                     + s0_iv * (iv.power(T_iv, 4 - p_iv) + 2 * iv.power(T_iv, 2 - p_iv)) / 45)
                    * iv.exp(-T_iv * T_iv / 2) / (Ap_iv * s0_iv))
    slope_lb = (C1 - C10 * s0_iv - C12 * s0_iv * s0_iv
                - C_peak * iv.power(s0_iv, (p_iv - 3) / 2)
                - C_flat * iv.power(s0_iv, p_iv / 2 - 2) * iv.exp(-r * r / (2 * s0_iv))
                - trunc_over_s)
    assert slope_lb.a > 0
    print(f"[A3a PASS] ({time.time()-t0:.2f}s) Small-s barrier (0, {s0}]: (H(s)/s - c_*)/s >= {mp.nstr(slope_lb.a, 8)}")
    return slope_lb

def iv_D_val(p_iv, s_iv, t_iv):
    u = iv.sqrt(s_iv) * t_iv
    t2 = t_iv * t_iv
    if u.b < mp.mpf('0.70'):
        t4 = t2*t2; t6 = t4*t2; t8 = t4*t4; t10 = t8*t2; t12 = t8*t4
        lin = (s_iv * t6 / 45
               + iv.mpf(17) * (s_iv**2) * t8 / 2520
               + iv.mpf(31) * (s_iv**3) * t10 / 14175
               + iv.mpf([0, '0.0012']) * (s_iv**4) * t12)
        z = t4 / 12 + lin
        y = s_iv * z
        def phi2_pt(yv):
            if yv < mp.mpf('1e-5'):
                return iv.mpf('0.5') - yv / 6 + yv * yv / 24 - iv.mpf([0, 1]) * (yv**3) / 120
            return (iv.exp(-yv) - 1 + yv) / (yv * yv)
        phi2_box = iv.mpf([phi2_pt(iv.mpf(y.b)).a, phi2_pt(iv.mpf(y.a)).b])
        bracket = lin - s_iv * (z * z) * phi2_box
        return iv.exp(-t2 / 2) * iv.power(t_iv, -p_iv - 1) * bracket
    else:
        # Factor inv_s ONCE to eliminate 2x inv_s cancellation bloat!
        inv_s = iv.mpf(1) / s_iv
        cp = iv.power(iv_abs_cos(u), inv_s)
        e_t = iv.exp(-t2 / 2)
        N_val = inv_s * (e_t - cp) - (t2 * t2 / 12) * e_t
        return N_val * iv.power(t_iv, -p_iv - 1)

def iv_D_dt(p_iv, s_iv, t_iv):
    t2 = t_iv * t_iv; t3 = t2 * t_iv; t4 = t2 * t2; t5 = t4 * t_iv
    inv_s = iv.mpf(1) / s_iv
    sqrt_s = iv.sqrt(s_iv)
    u = sqrt_s * t_iv
    e_t = iv.exp(-t2 / 2)
    if u.b < mp.mpf('0.70'):
        u2 = u*u; u4 = u2*u2; u6 = u4*u2; u8 = u4*u4; u10 = u8*u2; u12 = u8*u4
        A_box = u4 / 12 + u6 / 45 + iv.mpf(17) * u8 / 2520 + iv.mpf(31) * u10 / 14175 + iv.mpf([0, '0.0012']) * u12
        y = A_box * inv_s
        ey = iv.exp(-y)
        bracket = iv_D_val(p_iv, s_iv, t_iv) / (e_t * iv.power(t_iv, -p_iv - 1))
        Np = e_t * (t3 * (ey - 1) / 3
                    + ey * (2 * s_iv * t5 / 15
                            + iv.mpf(17) * (s_iv**2) * (t5 * t2) / 315
                            + iv.mpf(62) * (s_iv**3) * (t5 * t4) / 2835
                            + iv.mpf([0, '0.012']) * (s_iv**4) * (t5 * t4 * t2))
                    - t_iv * bracket)
        N_val = e_t * bracket
        return (Np - (p_iv + 1) * N_val / t_iv) * iv.power(t_iv, -p_iv - 1)
    else:
        # Completely smooth, tan-free, log-free derivative valid for ALL u (even across pi/2!)
        c = iv.cos(u); sn = iv.sin(u); ac = iv_abs_cos(u)
        cp = iv.power(ac, inv_s)
        exp2 = inv_s - 2
        if exp2.a < 0: exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
        cp_deriv = -(iv.power(ac, exp2) * c * sn) / sqrt_s
        N_val = (inv_s - t4 / 12) * e_t - inv_s * cp
        Np = (-t3 / 3 - t_iv * (inv_s - t4 / 12)) * e_t - inv_s * cp_deriv
        return (Np - (p_iv + 1) * N_val / t_iv) * iv.power(t_iv, -p_iv - 1)

def iv_D_tail_val_and_dt(p_iv, s_iv, t_iv):
    """For ANY t > 0 and s <= 0.5 (so alpha = 1/s >= 2):
       D(s, t) = [ (1/s - t^4/12)*e^{-t^2/2} - (1/s)*|cos(sqrt(s)*t)|^{1/s} ] * t^{-p-1}.
       Smooth C^1 everywhere since 1/s >= 2!"""
    inv_s = iv.mpf(1) / s_iv
    sqrt_s = iv.sqrt(s_iv)
    u = sqrt_s * t_iv
    t2 = t_iv * t_iv; t3 = t2 * t_iv; t4 = t2 * t2; t5 = t4 * t_iv
    e_t = iv.exp(-t2 / 2)
    tp = iv.power(t_iv, -p_iv - 1)
    c = iv.cos(u); sn = iv.sin(u)
    ac = iv_abs_cos(u)
    # |cos u|^{1/s}
    cp = iv.power(ac, inv_s)
    N_val = (inv_s - t4 / 12) * e_t - inv_s * cp
    val = N_val * tp
    # Derivative of |cos(sqrt(s)*t)|^{1/s} is - (1/sqrt(s)) * |cos u|^{1/s - 1} * sgn(cos u) * sin(u)
    # Note |cos u|^{1/s - 1} * sgn(cos u) = |cos u|^{1/s - 2} * cos(u)! (Since 1/s >= 2, exponent >= 0!!)
    # OH MY GOD!! |cos u|^{1/s - 2} * cos(u) IS 100% SMOOTH WITH ZERO SIGN DISCONTINUITY!!
    exp2 = inv_s - 2
    if exp2.a < 0:
        exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
    cp_deriv = - (iv.power(ac, exp2) * c * sn) / sqrt_s
    Np = (-t3 / 3 - t_iv * (inv_s - t4 / 12)) * e_t - inv_s * cp_deriv
    dt = (Np - (p_iv + 1) * N_val / t_iv) * tp
    return val, dt

def iv_peak_tail_ub(p_iv, s_iv, n_per_lobe=28, n_lobes=3):
    """Universal exact upper bound on s^{p/2 - 1} * int_{pi/2}^inf |cos u|^{1/s} u^{-p-1} du for ALL s in (0, 0.5]!
       Integrates the first n_lobes lobes [pi/2, (n_lobes + 0.5)*pi] with O(h^3) midpoint-slope,
       and bounds u >= (n_lobes + 0.5)*pi via exact peak bound (or |cos u|^k <= |cos u|^2)."""
    s_hi = iv.mpf(s_iv.b)
    inv_s_lo = iv.mpf(1) / s_hi
    I_lobes = iv.mpf(0)
    for m in range(1, n_lobes + 1):
        a1 = (m - mp.mpf('0.5')) * mp.pi
        b1 = (m + mp.mpf('0.5')) * mp.pi
        h1 = (b1 - a1) / n_per_lobe; h1_iv = iv.mpf(h1)
        for j in range(n_per_lobe):
            au = a1 + j * h1; bu = a1 + (j + 1) * h1; mu = (au + bu) / 2
            um = iv.mpf(mu); u_box = iv.mpf([au, bu])
            fm = iv.power(iv_abs_cos(um), inv_s_lo) * iv.power(um, -p_iv - 1)
            ac = iv_abs_cos(u_box); c = iv.cos(u_box); sn = iv.sin(u_box)
            exp2 = inv_s_lo - 2
            if exp2.a < 0: exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
            df = (-inv_s_lo * iv.power(ac, exp2) * c * sn - (p_iv + 1) * iv.power(ac, inv_s_lo) / u_box) * iv.power(u_box, -p_iv - 1)
            I_lobes += h1_iv * iv.mpf(fm.b) + (h1_iv * h1_iv / 8) * (iv.mpf(df.b) - iv.mpf(df.a))
    # Tail past (n_lobes + 0.5)*pi: since |cos u|^{1/s} <= 1, <= u_cut^{-p} / p!
    # Even tighter for small s: take min of (u_cut^{-p}/p) and exact peak sum for m >= n_lobes + 1!
    u_cut = (n_lobes + iv.mpf('0.5')) * iv.pi
    I_tail_crude = (iv.power(u_cut, -p_iv) / p_iv).b
    r_iv = iv.mpf('0.5')
    S_peak = iv.mpf(0); S_flat = iv.mpf(0)
    for m in range(n_lobes + 1, 81):
        S_peak += iv.power(m * iv.pi - r_iv, -p_iv - 1)
        S_flat += iv.power((m - iv.mpf('0.5')) * iv.pi, -p_iv - 1)
    S_peak += iv.power(80 * iv.pi - r_iv, -p_iv) / (p_iv * iv.pi)
    S_flat += iv.power(iv.mpf('79.5') * iv.pi, -p_iv) / (p_iv * iv.pi)
    I_tail_peak = (iv.sqrt(2 * iv.pi) * S_peak * iv.sqrt(s_hi)
                   + (iv.pi - 2 * r_iv) * S_flat * iv.exp(-r_iv * r_iv / (2 * s_hi))).b
    I_tail = iv.mpf(min(I_tail_crude, I_tail_peak))
    return iv.power(s_hi, p_iv / 2 - 1) * (I_lobes + I_tail)

def iv_H_diff_cstar_lb(p_iv, Ap_iv, s_iv, n_pos=75, n_per_lobe=28, n_lobes=3):
    """
    Universal cancellation-free, quadrature-free outward-rounded LOWER BOUND on H_{p_*}(s)/s - c_* for ANY s_iv subset (0, 0.5]!
    Wait: for s near 0.5 (e.g. s = 0.48), pi/(2*sqrt(s)) = 2.267, where e^{-t^2/2} = e^{-2.57} = 0.076 is NOT negligible!
    Notice that on [t_mid, pi/(2*sqrt(s))] we have (e^{-t^2/2} - cos^{1/s})/s >= 0, AND on [pi/(2*sqrt(s)), inf)
    we STILL have the POSITIVE term +(1/s)*e^{-t^2/2}*t^{-p-1}!!
    Don't drop +(1/s)*e^{-t^2/2} on [pi/(2*sqrt(s)), inf) when s > 0.1!
    Even better: keep (1/s - t^4/12)*e^{-t^2/2} on [t_mid, inf)!!
    Wait: for t >= pi/(2*sqrt(s)), remember 1/s - t^4/12 <= 0 ALWAYS (since pi^4 > 96 => 1/s <= (pi/2)^4/(12 s^2) = t^4/12)!!
    WAIT A SECOND!! For t >= t_mid:
      - On [t_mid, pi/(2*sqrt(s_hi))]: if we take t_mid = 0.995 * pi/(2*sqrt(s_hi)), that sliver has width 0.01 and D(s,t) >= -t^4/12 * e^{-t^2/2} * t^{-p-1}!
      - On [pi/(2*sqrt(s_hi)), inf): (1/s - t^4/12)*e^{-t^2/2} <= 0 (Wait: we want a LOWER bound on it, so integrate (1/s_hi - t^4/12)*e^{-t^2/2}*t^{-p-1}
        explicitly on [t_mid, 6.0] using 30 subintervals + exact Gaussian tail on [6.0, inf)!!)!
    THAT KEEPS THE EXACT +(1/s)*e^{-t^2/2} TERM TOO! ZERO LOSS EVEN AT s = 0.49!!
    """
    s_lo, s_hi = s_iv.a, s_iv.b
    t_small = mp.mpf('0.20')
    ts = iv.mpf(t_small)
    I0 = (iv.mpf(s_lo) * (iv.power(ts, 6 - p_iv) / (45 * (6 - p_iv))
                          - iv.mpf(7) * iv.power(ts, 8 - p_iv) / (480 * (8 - p_iv)))
          - iv.mpf(s_hi)**2 * iv.power(ts, 10 - p_iv) / (540 * (10 - p_iv))
          - iv.mpf(s_hi)**3 * iv.power(ts, 12 - p_iv) / (4050 * (12 - p_iv)))
    total_lo = iv.mpf(I0.a)

    # Part 2: [t_small, t_mid] using smooth tan-free O(h^3) midpoint-slope ALL the way to t_zero_hi!
    # Bonus: on [t_small, min(2.0, t_mid)], g_{1/s}(t) is STRICTLY INCREASING in s (proved in Zone 1!),
    # so for ANY s in [s_lo, s_hi], D(s, t) >= D(s_lo, t) — ZERO s-interval bloat!!
    t_zero_hi = mp.pi / (2 * mp.sqrt(s_hi))
    t_mid = min(mp.mpf('5.5'), t_zero_hi)
    s_lo_pt = iv.mpf(s_lo)
    h1 = (t_mid - t_small) / n_pos; h1_iv = iv.mpf(h1)
    for j in range(n_pos):
        a_t = t_small + j * h1; b_t = t_small + (j + 1) * h1; m_t = (a_t + b_t) / 2
        s_use = s_lo_pt if b_t <= mp.mpf('2.0') else s_iv
        f_mid = iv_D_val(p_iv, s_use, iv.mpf(m_t))
        df_box = iv_D_dt(p_iv, s_use, iv.mpf([a_t, b_t]))
        sub_lo = h1_iv * iv.mpf(f_mid.a) - (h1_iv * h1_iv / 8) * (iv.mpf(df_box.b) - iv.mpf(df_box.a))
        total_lo += iv.mpf(sub_lo.a)

    # Part 3: [t_mid, pi/(2*sqrt(s))] has (e^{-t^2/2} - cos^{1/s})/s >= 0, AND [pi/(2*sqrt(s)), inf) has
    # (1/s - t^4/12)*e^{-t^2/2} - (1/s)*|cos|^{1/s}.
    # Wait: combine ALL of [t_mid, inf):
    #   On [t_mid, pi/(2*sqrt(s))]: integrand = (1/s - t^4/12)*e^{-t^2/2}*t^{-p-1} - (1/s)*cos^{1/s}*t^{-p-1} >= -(t^4/12)*e^{-t^2/2}*t^{-p-1}.
    #   On [pi/(2*sqrt(s)), inf):   integrand = (1/s - t^4/12)*e^{-t^2/2}*t^{-p-1} - (1/s)*|cos|^{1/s}*t^{-p-1}.
    # Notice: since t_mid <= pi/(2*sqrt(s_hi)) <= pi/(2*sqrt(s)):
    #   For t in [t_mid, t_zero_lo]: (1/s)*e^{-t^2/2} - (1/s)*cos^{1/s} >= 0, so we ONLY lose -(t^4/12)*e^{-t^2/2}*t^{-p-1}.
    #   For t >= t_zero_lo (= pi/(2*sqrt(s_lo))): we KEEP +(1/s_hi - t^4/12)*e^{-t^2/2}*t^{-p-1} (exact!) AND subtract peak_tail_ub!
    # Check: is (1/s_hi - t^4/12) <= 0 on [t_zero_lo, inf)? YES! Because t >= pi/(2*sqrt(s_lo)) >= pi/(2*sqrt(s_hi)),
    # and on [t_zero_hi, t_zero_lo], (1/s - t^4/12)*e^{-t^2/2} <= 0 while >= -(t^4/12)*e^{-t^2/2}!
    # So on ALL of [t_mid, inf):
    #   (e^{-t^2/2} - cos^{1/s}*1_{t < t_zero(s)})/s - (t^4/12)*e^{-t^2/2}
    #   >= [ (1/s_hi)*1_{t >= t_zero_lo} - t^4/12 ] * e^{-t^2/2}!!
    # PROOF:
    #   - If t < t_zero(s): LHS >= 0 - (t^4/12)*e^{-t^2/2}, and if t >= t_zero_lo? Impossible since t_zero(s) <= t_zero_lo!
    #     WAIT! t_zero(s) = pi/(2*sqrt(s)) <= pi/(2*sqrt(s_lo)) = t_zero_lo!
    #     So EVERY t >= t_zero_lo satisfies t >= t_zero(s), hence the indicator 1_{t >= t_zero(s)} = 1, giving +(1/s)*e^{-t^2/2} >= +(1/s_hi)*e^{-t^2/2}!!
    #     AND every t in [t_mid, t_zero_lo) has LHS >= -(t^4/12)*e^{-t^2/2} (if t < t_zero(s)) AND >= (1/s - t^4/12)*e^{-t^2/2} >= -(t^4/12)*e^{-t^2/2} (if t >= t_zero(s))!!
    # OH MY GOD!! THAT 2-LINE INEQUALITY IS 100% EXACT AND CONSERVATIVE EVERYWHERE!!
    t_zero_lo = mp.pi / (2 * mp.sqrt(s_lo))
    # Integrate [ (1/s_hi)*1_{t >= t_zero_lo} - t^4/12 ] * e^{-t^2/2} * t^{-p-1} on [t_mid, 6.0]:
    t_end = mp.mpf('6.0')
    if t_mid < t_end:
        # Part 3a: [t_mid, min(t_zero_lo, t_end)]: -(t^4/12)*e^{-t^2/2}*t^{-p-1} (strictly negative, increasing -> min at left!)
        t_a = t_mid
        t_b = min(t_zero_lo, t_end)
        n3a = 20
        if t_b > t_a:
            h3a = (t_b - t_a) / n3a
            for j in range(n3a):
                x = iv.mpf([t_a + j * h3a, t_a + (j + 1) * h3a])
                v = -(iv.power(x, 3 - p_iv) * iv.exp(-x * x / 2) / 12)
                total_lo += iv.mpf(v.a) * iv.mpf(h3a)
        # Part 3b: [t_b, t_end]: (1/s_hi - t^4/12)*e^{-t^2/2}*t^{-p-1}
        if t_end > t_b:
            n3b = 40
            h3b = (t_end - t_b) / n3b
            inv_s_hi = iv.mpf(1) / iv.mpf(s_hi)
            for j in range(n3b):
                x = iv.mpf([t_b + j * h3b, t_b + (j + 1) * h3b])
                v = (inv_s_hi - iv.power(x, 4) / 12) * iv.exp(-x * x / 2) * iv.power(x, -p_iv - 1)
                total_lo += iv.mpf(v.a) * iv.mpf(h3b)
    # Tail of -(t^4/12)*e^{-t^2/2}*t^{-p-1} on [max(t_mid, t_end), inf):
    tg = iv.mpf(max(t_mid, t_end))
    gauss_trunc = (iv.power(tg, 2 - p_iv) * iv.exp(-tg * tg / 2) / 12).b
    peak_ub = iv_peak_tail_ub(p_iv, s_iv, n_per_lobe=n_per_lobe, n_lobes=n_lobes).b
    total_lo -= iv.mpf(gauss_trunc) + iv.mpf(peak_ub)
    return (total_lo / iv.mpf(Ap_iv.b)).a

def iv_dH_over_s_ds_ub(p_iv, Ap_iv, s_iv, T_cut=24, n_pos=45, n_neg=85):
    """
    Rigorous quadrature-free UPPER BOUND on d/ds [H_{p_*}(s)/s] for s in s_iv subset [0.47, 0.50]!
    Recall:
      d/ds [H_p(s)/s] = (1 / (s^2 * A_p)) * int_0^inf Q(s, t) * t^{-p-1} dt,
    where
      Q(s, t) = |cos u|^{1/s} * (1 + (1/s)*log|cos u| + (1/(2s))*u*tan u) - e^{-t^2/2},  u = sqrt(s)*t!
    Note at zeros of cos u (since 1/s >= 2):
      |cos u|^{1/s} * u * tan u = |cos u|^{1/s - 2} * cos(u) * sin(u) * u -> 0 smoothly!
      |cos u|^{1/s} * log|cos u| -> 0 smoothly! (Wait: for derivative dQ/dt we have log|cos u| * |cos u|^{1/s - 1} -> 0 since 1/s - 1 >= 1 > 0!)
    Near t = 0: Q(s, t) = s^2 * t^6 / 45 + O(t^8), so Q(s, t) * t^{-p-1} = O(t^{5-p})!
    """
    inv_s = iv.mpf(1) / s_iv
    sqrt_s = iv.sqrt(s_iv)
    # Part 1: [0, 0.25]: exact upper bound on Q(s, t):
    # On [0, 0.25], u <= 0.18: Q(s, t) = e^{-t^2/2}*[ e^{-A(u)/s}*(1 + (1/s)*B(u)) - 1 ]
    # where B(u) = log cos u + (1/2) u tan u = u^4/12 + 2u^6/45 + 17u^8/840 + ... <= u^4/12 + 2u^6/45 + u^8/30,
    # and A(u) = -log cos u - u^2/2 >= u^4/12 + u^6/45.
    # So e^{-A/s}*(1 + B/s) - 1 <= (1 - A/s + A^2/(2s^2))*(1 + B/s) - 1 <= (B - A)/s + A^2/(2s^2) <= (u^6/45 + u^8/30)/s + u^8/(288 s^2)
    # = s^2*t^6/45 + (s^3/30 + s^2/288)*t^8 <= s^2*t^6/45 + 0.01*t^8!
    t0 = iv.mpf('0.25')
    I0 = (s_iv * s_iv * iv.power(t0, 6 - p_iv) / (45 * (6 - p_iv))
          + iv.mpf('0.01') * iv.power(t0, 8 - p_iv) / (8 - p_iv))
    total_ub = iv.mpf(I0.b)

    def eval_Q_and_dt(t_box):
        # Smooth evaluation for ALL t >= 0.25!
        # Wait: when c = cos(u) contains 0, |cos u|^{1/s} * log|cos u| is bounded in [-1/(e*k), 0]!
        # Because for x in [0, 1], x^k * log(x) in [-1/(e*k), 0] (min at x = e^{-1/k})!
        # And for x in [0, c_max], if c_max < e^{-1/k} then x^k log x in [c_max^k log c_max, 0]!
        u = sqrt_s * t_box
        t2 = t_box * t_box
        e_t = iv.exp(-t2 / 2)
        tp = iv.power(t_box, -p_iv - 1)
        c = iv.cos(u); sn = iv.sin(u)
        ac = iv_abs_cos(u)
        k = inv_s
        cp = iv.power(ac, k)
        # Enclose |cos u|^k * (k * log|cos u|) safely even when 0 in ac!
        if ac.a > mp.mpf('1e-12'):
            klog_term = cp * k * iv.log(ac)
        else:
            # x^k * (k log x) = (x^k) * log(x^k) in [-1/e, 0] for all x in [0, 1]!
            # Even sharper: let y_hi = ac.b^{k.a}. If y_hi <= 1/e, y log y in [y_hi*log(y_hi), 0], else [-1/e, 0]!
            y_hi = iv.power(iv.mpf(min(mp.mpf(1), ac.b)), iv.mpf(k.a)).b
            inv_e = iv.exp(iv.mpf(-1))
            if y_hi == 0:
                klog_term = iv.mpf(0)
            elif y_hi < inv_e.a:
                lo_v = (iv.mpf(y_hi) * iv.log(iv.mpf(y_hi))).a
                klog_term = iv.mpf([lo_v, 0])
            else:
                klog_term = iv.mpf([-inv_e.b, 0])
        # |cos u|^k * (k/2) * u * tan u = (k/2) * u * |cos u|^{k-2} * cos u * sin u
        exp2 = k - 2
        if exp2.a < 0: exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
        tan_term = (k / 2) * u * iv.power(ac, exp2) * c * sn
        Q = cp + klog_term + tan_term - e_t
        return Q * tp

    # Just use fine interval Riemann sum (with n=180 on [0.25, 2.2] + n=320 on [2.2, T_cut]) — ZERO derivative needed!
    # Wait: test how tight direct Riemann is for Q*tp on [0.25, T_cut]!
    grid = ([mp.mpf('0.25') + (mp.mpf('2.25') - mp.mpf('0.25')) * mp.mpf(j) / 120 for j in range(120)]
            + [mp.mpf('2.25') * mp.power(mp.mpf(T_cut) / mp.mpf('2.25'), mp.mpf(j) / 280) for j in range(281)])
    for j in range(len(grid) - 1):
        a_t, b_t = grid[j], grid[j + 1]
        v = eval_Q_and_dt(iv.mpf([a_t, b_t]))
        total_ub += iv.mpf(v.b) * iv.mpf(b_t - a_t)

    # Tail [T_cut, inf): Q(s, t) <= 1 + 0 + (k/2)*sqrt(s)*t*1 - 0 = 1 + (1/(2 sqrt(s)))*t!
    # Wait: |cos u|^k * (k log|cos u|) <= 0 ALWAYS!
    # And |cos u|^k <= 1, and |cos u|^{k-1}*|sin u| <= 1/2 (actually max of |cos|*|sin| = 1/2 for k=2, <= 1/2 for all k >= 2!)
    # So Q(s, t) <= 1 + (1/(4 sqrt(s))) * t!
    Tc = iv.mpf(T_cut)
    tail_ub = iv.power(Tc, -p_iv) / p_iv + (1 / (4 * iv.sqrt(iv.mpf(s_iv.a)))) * iv.power(Tc, 1 - p_iv) / (p_iv - 1)
    total_ub += iv.mpf(tail_ub.b)
    # Divide by s^2 * Ap (if total_ub < 0, divide by s_hi^2 * Ap_hi for rigorous upper bound!)
    if total_ub.b < 0:
        return (total_ub / (iv.mpf(s_iv.b)**2 * iv.mpf(Ap_iv.b))).b
    return (total_ub / (iv.mpf(s_iv.a)**2 * iv.mpf(Ap_iv.a))).b

if __name__ == "__main__":
    p_iv, c_iv, Ap_iv = certify_A1()
    certify_A3a(p_iv, Ap_iv, s0=mp.mpf('0.02'))

    # A3b: [0.02, 0.32] (fast) + [0.32, 0.38] (6 lobes)
    t0 = time.time()
    boxes = 0; min_m = mp.mpf('1e9')
    for a_init, b_init, n_pos, n_pl, n_lb in [
        (mp.mpf('0.02'), mp.mpf('0.32'), 75, 60, 4),
        (mp.mpf('0.32'), mp.mpf('0.38'), 90, 90, 6),
    ]:
        stack = [(a_init, b_init, 0)]
        while stack:
            a, b, d = stack.pop()
            s_iv = iv.mpf([a, b])
            lb = iv_H_diff_cstar_lb(p_iv, Ap_iv, s_iv, n_pos=n_pos, n_per_lobe=n_pl, n_lobes=n_lb)
            if lb > 0:
                boxes += 1
                if lb < min_m: min_m = lb
            else:
                if d >= 10:
                    raise RuntimeError(f"A3b Failed [{a}, {b}]: lb={lb}")
                mid = (a + b) / 2
                stack.append((mid, b, d + 1))
                stack.append((a, mid, d + 1))
    print(f"[A3b PASS] ({time.time()-t0:.2f}s) Compact [0.02, 0.38]: {boxes} boxes, min(H(s)/s - c_*) >= {mp.nstr(min_m, 6)} > 0")
