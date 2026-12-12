r"""
Part A5: Complete Quadrature-Free mpmath.iv Certification of Case 3
on the ENTIRE rectangle T = {(s1, lam) in [1/2, 1/sqrt(2)] x [0, 1]} \ {(1/2, 1)}!

Sub-certifications:
  A5-1: Corner Term 1 (lam = 1, 0 < delta <= 0.06, ALL p in (2, p*]) via exact concavity + disjoint lobe-sum.
  A5-2: Corner Term 2 (-d/dlam [M_p - c_{S2}(p)*q_eff] > 0 on C = [0.50, 0.56] x [0.85, 1.00], ALL p in (2, p*])
        via double-IBP kernel D_{s1, lam} + exact symmetrized IBP tail bound.
  A5-3: Upper Branch U_{s1, lam}(t) = int_0^t (m(u) - g_inf(u)) u^{-p*-1} du > 0 on (0, t_0]
        across ALL of T = [0.50, 1/sqrt(2)] x [0, 1] (together with M_{p*}/q_eff > c* and m < g_inf on (t_0, inf),
        proves ALL p in [p*, 4) on T \ {(1/2, 1)}!).
  A5-4: Exterior T \ C = Rect1 U Rect2, where:
          Rect1 = [0.50, 1/sqrt(2)] x [0.00, 0.85]
          Rect2 = [0.56, 1/sqrt(2)] x [0.85, 1.00]
        Certifies M_{p*}/q_eff > c*, I_{s1, lam}(u) > 0 on [3.8, inf), and R_{s1, lam}(t) > 0 on (0, 3.8]
        (proving BOTH p = p* AND ALL p in (2, p*] on T \ C!).
"""
import time
from multiprocessing import Pool
from mpmath import mp, iv

mp.dps = 20
iv.dps = 20

def iv_abs_cos(u):
    c = iv.cos(u)
    if c.a <= 0 <= c.b:
        return iv.mpf([0, max(-c.a, c.b)])
    return abs(c)

def iv_mu(p_iv):
    return iv.power(iv.mpf(2), p_iv / 2) * iv.gamma((p_iv + 1) / 2) / iv.sqrt(iv.pi)

def iv_A(p_iv):
    return iv.power(iv.mpf(2), 1 - p_iv / 2) * iv.gamma(2 - p_iv / 2) / (p_iv * (p_iv - 2) * iv_mu(p_iv))

def get_pstar_iv():
    # Bisect Phi(p) = log(25 - (p-1)^2) + log(Gamma((p+1)/2)) - log(12*sqrt(pi)) = 0
    # Phi(3.566) < 0 and Phi(3.567) > 0!
    lo, hi = mp.mpf('3.566'), mp.mpf('3.567')
    for _ in range(85):
        mid = (lo + hi) / 2
        m = iv.mpf(mid)
        x = m - 1
        val = iv.log(25 - x * x) + iv.log(iv.gamma((m + 1) / 2)) - iv.log(12 * iv.sqrt(iv.pi))
        if val.b < 0:
            lo = mid
        elif val.a > 0:
            hi = mid
        else:
            break
    p_iv = iv.mpf([lo, hi])
    c_iv = 2 * (iv_mu(p_iv) - iv.power(iv.mpf(2), p_iv / 2 - 1))
    c_edge = p_iv * (p_iv - 2) / 12 * iv_mu(p_iv)
    assert abs(c_iv - c_edge).b < mp.mpf('1e-16'), f"p_star mismatch: {p_iv}, {c_iv} vs {c_edge}"
    A_iv = iv_A(p_iv)
    return p_iv, c_iv, A_iv

P_STAR, C_STAR, A_STAR = get_pstar_iv()
S1_MAX = mp.mpf((iv.mpf(1) / iv.sqrt(iv.mpf(2))).b)  # rigorous upper bound on 1/sqrt(2)

# ==============================================================================
# A5-1: Corner Term 1 (lam = 1, 0 < delta <= 0.06, ALL p in (2, p*])
# ==============================================================================
def certify_A5_1():
    t0 = time.time()
    d0 = iv.mpf('0.06')
    # x = (1 - sqrt(1 - 4*d^2)) / 2 <= x0 for d in (0, d0]
    x0 = (1 - iv.sqrt(1 - 4 * d0 * d0)) / 2
    a_iv = iv.mpf([iv.sqrt(iv.mpf('0.5')).a, iv.sqrt(iv.mpf('0.5') + d0).b])
    b_iv = iv.mpf([iv.sqrt(iv.mpf('0.5') - d0).a, iv.sqrt(iv.mpf('0.5')).b])

    def check_p_interval(p_lo, p_hi):
        p_iv = iv.mpf([p_lo, p_hi])
        # Factor out (p - 2) on BOTH sides!
        # 1) inv_A_norm = 1 / (A_p * (p - 2)) = p * mu_p / (2^{1 - p/2} * Gamma(2 - p/2))
        mu_p = iv_mu(p_iv)
        inv_A_norm = p_iv * mu_p / (iv.power(iv.mpf(2), 1 - p_iv / 2) * iv.gamma(2 - p_iv / 2))

        # 2) c_{S2}(p) / (p - 2) = 2 * (mu_p - 2^{p/2 - 1}) / (p - 2)
        if p_lo < mp.mpf('2.05'):
            # By MVT on [2, p]: (mu_p - 2^{p/2-1})/(p-2) = d/dp [mu_p - 2^{p/2-1}] at xi in [2, p_hi]
            # d/dp mu_p = (1/2)*mu_p*(log 2 + psi((p+1)/2)), d/dp 2^{p/2-1} = (1/2)*2^{p/2-1}*log 2
            # Since psi is strictly increasing on (0, inf):
            #   psi((xi+1)/2) in [psi(3/2), psi((p_hi+1)/2)]!
            # And psi(3/2) = 2 - gamma - 2*log 2, psi(x) <= psi(3/2) + (x - 3/2)*psi'(3/2) with psi'(3/2) = pi^2/2 - 4!
            xi = iv.mpf([mp.mpf('2.0'), p_hi])
            psi32 = 2 - iv.euler - 2 * iv.log(iv.mpf(2))
            psi1_32 = iv.pi * iv.pi / 2 - 4
            psi_xi = iv.mpf([psi32.a, (psi32 + ((xi + 1) / 2 - iv.mpf('1.5')) * psi1_32).b])
            d_mu = iv.mpf('0.5') * iv_mu(xi) * (iv.log(iv.mpf(2)) + psi_xi)
            d_2 = iv.mpf('0.5') * iv.power(iv.mpf(2), xi / 2 - 1) * iv.log(iv.mpf(2))
            cS2_norm = 2 * (d_mu - d_2)
        else:
            cS2_norm = 2 * (mu_p - iv.power(iv.mpf(2), p_iv / 2 - 1)) / (p_iv - 2)

        # 3) h_{p/2}(x0) / (x0 * (p - 2)) = (1 - (1-x0)^{p/2} - x0^{p/2}) / (x0 * (p - 2))
        if p_lo < mp.mpf('2.05'):
            # By MVT on [2, p]: d/dp [1 - (1-x0)^{p/2} - x0^{p/2}] = -(1/2)*((1-x0)^{xi/2}*log(1-x0) + x0^{xi/2}*log(x0))
            xi = iv.mpf([mp.mpf('2.0'), p_hi])
            h_norm = -iv.mpf('0.5') * (iv.power(1 - x0, xi / 2) * iv.log(1 - x0) + iv.power(x0, xi / 2) * iv.log(x0)) / x0
        else:
            h_norm = (1 - iv.power(1 - x0, p_iv / 2) - iv.power(x0, p_iv / 2)) / (x0 * (p_iv - 2))

        lhs_norm = iv.power(iv.mpf(2), p_iv / 2 - 1) * h_norm - 2 * cS2_norm

        # 4) Upper bound on E_p(delta) / (x * (p - 2)) using exact disjoint negative-lobe sum:
        #    On each disjoint lobe [t_m, t_m'] (1 <= m <= M = floor(b/(a-b) + 1/2)):
        #      int_{t_m}^{t_m'} |cos(at)cos(bt)| t^{-p-1} dt <= t_m^{-p-1} * (ab/6) * L_m^3
        #    Summing with sum_{m=1}^M (m - 1/2)^{2-p} <= 2^{p-2} + (3/2)^{2-p} * (b / sqrt(2*x)):
        #      E1 / (x*(p-2)) <= (2/3) * inv_A_norm * a^{p-1} * pi^{2-p} / b * ((3/2)^{2-p} + 2^{p-2} * sqrt(2*x0) / b)
        E1_norm = ((iv.mpf(2) / 3) * inv_A_norm * iv.power(a_iv, p_iv - 1) * iv.power(iv.pi, 2 - p_iv) / b_iv
                   * (iv.power(iv.mpf('1.5'), 2 - p_iv) + iv.power(iv.mpf(2), p_iv - 2) * iv.sqrt(2 * x0) / b_iv))
        #    Tail on [t_{M+1}, inf) with t_{M+1} = (M+1/2)*pi/a > b*pi / (a*sqrt(2*x)):
        #      E2 / (x*(p-2)) <= (2 / p) * inv_A_norm * (a * sqrt(2) / (b * pi))^p * x0^{p/2 - 1}
        E2_norm = (2 / p_iv) * inv_A_norm * iv.power(a_iv * iv.sqrt(iv.mpf(2)) / (b_iv * iv.pi), p_iv) * iv.power(x0, p_iv / 2 - 1)
        margin = lhs_norm - E1_norm - E2_norm
        return margin

    stack = [(mp.mpf('2.0'), P_STAR.b, 0)]
    boxes = 0; min_m = mp.mpf('1e9')
    while stack:
        p0, p1, d = stack.pop()
        m = check_p_interval(p0, p1)
        if m.a > 0:
            boxes += 1
            min_m = min(min_m, m.a)
        else:
            if d >= 12:
                raise RuntimeError(f"A5-1 failed on p=[{p0},{p1}]: {m}")
            pm = (p0 + p1) / 2
            stack.append((pm, p1, d + 1)); stack.append((p0, pm, d + 1))
    print(f"[A5-1 PASS] ({time.time()-t0:.2f}s) Corner Term 1 (lam=1, 0<delta<=0.06, ALL p in (2, p*]): {boxes} 1D boxes, min margin/(p-2) >= {mp.nstr(min_m, 6)}")
    return boxes, min_m

# ==============================================================================
# Core helpers for 2D (s1, lam) on T = [0.5, 1/sqrt(2)] x [0, 1]
# ==============================================================================
def iv_c2_pow(s1_iv, lam_iv, t_iv):
    """Exact enclosure of |cos(sqrt(lam*(1-s1))*t)|^{1/lam}, smooth all the way to lam = 0!"""
    beta = 1 - s1_iv
    w2 = iv.sqrt(lam_iv * beta) * t_iv
    if w2.b < mp.mpf('0.95'):
        t2 = t_iv * t_iv; bt2 = beta * t2
        u2 = lam_iv * bt2; u4 = u2 * u2; u6 = u4 * u2; u8 = u4 * u4; u10 = u8 * u2
        # -log(|cos w2|^{1/lam}) = bt2/2 + lam*bt2^2/12 + lam^2*bt2^3/45 + ... (valid for w2 <= 0.95 since rem <= 0.0006*u12 < 0.0012*u12)
        ex = -(bt2 / 2 + bt2 * u2 / 12 + bt2 * u4 / 45 + iv.mpf(17) * bt2 * u6 / 2520
               + iv.mpf(31) * bt2 * u8 / 14175 + iv.mpf([0, '0.0012']) * bt2 * u10)
        return iv.exp(ex)
    else:
        ac2 = iv_abs_cos(w2)
        return iv.power(ac2, iv.mpf(1) / lam_iv)

def iv_m_minus_ginf_taylor(s1_iv, lam_iv, t_iv):
    """Cancellation-free enclosure of m_{s1, lam}(t) - (t^4/12)*e^{-t^2/2} for w1 = sqrt(s1)*t < 0.75!"""
    beta = 1 - s1_iv
    q = s1_iv * s1_iv + lam_iv * beta * beta
    t2 = t_iv * t_iv; t4 = t2 * t2; t6 = t4 * t2; t8 = t4 * t4; t10 = t8 * t2; t12 = t8 * t4
    # -log(|cos w1| * |cos w2|^{1/lam}) = t^2/2 + q*t^4/12 + r3*t^6/45 + 17*r4*t^8/2520 + 31*r5*t^{10}/14175 + [0,0.0012]*r6*t^{12}
    # where r_m = s1^m + lam^{m-1} * beta^m
    s1_3 = s1_iv**3; b3 = beta**3
    r3 = s1_3 + (lam_iv**2) * b3
    r4 = s1_3 * s1_iv + (lam_iv**3) * b3 * beta
    r5 = r4 * s1_iv  # wait: exact!
    r5 = (s1_iv**5) + (lam_iv**4) * (beta**5)
    r6 = (s1_iv**6) + (lam_iv**5) * (beta**6)
    lin = (r3 * t6 / 45 + iv.mpf(17) * r4 * t8 / 2520
           + iv.mpf(31) * r5 * t10 / 14175 + iv.mpf([0, '0.0012']) * r6 * t12)
    y = q * t4 / 12 + lin
    def phi2_pt(yv):
        if yv < mp.mpf('1e-5'): return iv.mpf('0.5') - yv / 6 + iv.mpf([0, 1]) * yv * yv / 24
        return (iv.exp(-yv) - 1 + yv) / (yv * yv)
    p2 = iv.mpf([phi2_pt(iv.mpf(y.b)).a, phi2_pt(iv.mpf(y.a)).b])
    return iv.exp(-t2 / 2) * (lin - y * y * p2) / q

def iv_dm_minus_ginf_taylor(s1_iv, lam_iv, t_iv):
    """Cancellation-free exact derivative d/dt [ m_{s1, lam}(t) - (t^4/12)*e^{-t^2/2} ] for w1 <= 0.95!"""
    beta = 1 - s1_iv
    q = s1_iv * s1_iv + lam_iv * beta * beta
    t2 = t_iv * t_iv; t3 = t2 * t_iv; t4 = t2 * t2; t5 = t4 * t_iv
    t6 = t4 * t2; t7 = t6 * t_iv; t8 = t4 * t4; t9 = t8 * t_iv
    t10 = t8 * t2; t11 = t10 * t_iv; t12 = t8 * t4
    r3 = (s1_iv**3) + (lam_iv**2) * (beta**3)
    r4 = (s1_iv**4) + (lam_iv**3) * (beta**4)
    r5 = (s1_iv**5) + (lam_iv**4) * (beta**5)
    r6 = (s1_iv**6) + (lam_iv**5) * (beta**6)
    lin = (r3 * t6 / 45 + iv.mpf(17) * r4 * t8 / 2520
           + iv.mpf(31) * r5 * t10 / 14175 + iv.mpf([0, '0.0012']) * r6 * t12)
    dlin = (2 * r3 * t5 / 15 + iv.mpf(17) * r4 * t7 / 315
            + iv.mpf(62) * r5 * t9 / 2835 + iv.mpf([0, '0.016']) * r6 * t11)
    y = q * t4 / 12 + lin
    dy = q * t3 / 3 + dlin
    mg = iv_m_minus_ginf_taylor(s1_iv, lam_iv, t_iv)
    # 1 - e^{-y} = y * phi1(y) with phi1(y) in [e^{-y}, 1] (cancellation-free!)
    one_minus_ey = y * iv.mpf([iv.exp(-y).a, 1])
    return -t_iv * mg + iv.exp(-t2 / 2) * (dlin - one_minus_ey * dy) / q

def iv_m_val(s1_iv, lam_iv, t_iv):
    beta = 1 - s1_iv
    q = s1_iv * s1_iv + lam_iv * beta * beta
    c1 = iv_abs_cos(iv.sqrt(s1_iv) * t_iv)
    c2 = iv_c2_pow(s1_iv, lam_iv, t_iv)
    return (iv.exp(-t_iv * t_iv / 2) - c1 * c2) / q

def iv_dm_dt(s1_iv, lam_iv, t_iv):
    """Exact enclosure of d/dt [ m_{s1, lam}(t) ] on t_iv where s1_iv > 0 (handles lam = 0 cleanly!)."""
    beta = 1 - s1_iv
    q = s1_iv * s1_iv + lam_iv * beta * beta
    w1 = iv.sqrt(s1_iv) * t_iv
    c1_raw = iv.cos(w1); s1_raw = iv.sin(w1); ac1 = iv_abs_cos(w1)
    # d/dt |cos w1| = -sqrt(s1) * sgn(cos w1) * sin(w1)
    if c1_raw.a > 0:
        dc1 = -iv.sqrt(s1_iv) * s1_raw
    elif c1_raw.b < 0:
        dc1 = iv.sqrt(s1_iv) * s1_raw
    else:
        # Crosses zero of cos w1: |dc1| <= sqrt(s1)
        smax = iv.sqrt(s1_iv).b
        dc1 = iv.mpf([-smax, smax])

    # c2 and dc2/dt:
    w2 = iv.sqrt(lam_iv * beta) * t_iv
    c2 = iv_c2_pow(s1_iv, lam_iv, t_iv)
    if w2.b < mp.mpf('0.95'):
        # d/dt log(c2) = -sqrt(beta/lam) * tan(w2) = -beta * t * (tan(w2) / w2)
        # tan(w)/w = 1 + w^2/3 + 2*w^4/15 + 17*w^6/315 + [0, 0.09]*w^8 for w <= 0.95!
        w2_2 = w2 * w2; w2_4 = w2_2 * w2_2; w2_6 = w2_4 * w2_2; w2_8 = w2_4 * w2_4
        tan_over_w = 1 + w2_2 / 3 + 2 * w2_4 / 15 + iv.mpf(17) * w2_6 / 315 + iv.mpf([0, '0.09']) * w2_8
        dc2 = -c2 * beta * t_iv * tan_over_w
    else:
        k = iv.mpf(1) / lam_iv
        c2_raw = iv.cos(w2); s2_raw = iv.sin(w2); ac2 = iv_abs_cos(w2)
        # d/dt (|cos w2|^k) = -k * sqrt(lam*beta) * |cos w2|^{k-1} * sgn(cos w2) * sin(w2)
        #                   = -sqrt(beta/lam) * |cos w2|^{k-1} * sgn(cos w2) * sin(w2)
        coeff = iv.sqrt(beta / lam_iv)
        exp1 = k - 1
        if exp1.a < 0: exp1 = iv.mpf([0, max(mp.mpf(0), exp1.b)])
        p1 = iv.power(ac2, exp1)
        if c2_raw.a > 0:
            dc2 = -coeff * p1 * s2_raw
        elif c2_raw.b < 0:
            dc2 = coeff * p1 * s2_raw
        else:
            bmax = (coeff * p1).b
            dc2 = iv.mpf([-bmax, bmax])

    dprod = dc1 * c2 + ac1 * dc2
    return (-t_iv * iv.exp(-t_iv * t_iv / 2) - dprod) / q

# ==============================================================================
# A5-3: Upper Branch U_{s1, lam}(t) > 0 on (0, t_0] across ALL of T!
# ==============================================================================
def certify_A5_3():
    t0 = time.time()
    # Step 1: On (0, 0.70]: prove m(t) - g_inf(t) > 0 analytically / via Taylor (lin - y^2*p2 > 0)!
    # Notice: (r3/45 - q^2/288) >= (3/160)*q^2, and we check iv_m_minus_ginf_taylor(T, [0, 0.70])/t^6 > 0!
    def check_box_U(s1_iv, lam_iv):
        beta = 1 - s1_iv
        q = s1_iv * s1_iv + lam_iv * beta * beta
        # (i) Check (lin - y^2*p2) / t^6 > 0 on t in [0, 1.10] (sqrt(s1)*1.10 <= 0.925 < 0.95!)
        t_small = iv.mpf([0, '1.10'])
        t2 = t_small * t_small; t4 = t2 * t2; t6 = t4 * t2
        r3 = (s1_iv**3) + (lam_iv**2) * (beta**3)
        r4 = (s1_iv**4) + (lam_iv**3) * (beta**4)
        r5 = (s1_iv**5) + (lam_iv**4) * (beta**5)
        r6 = (s1_iv**6) + (lam_iv**5) * (beta**6)
        lin_over_t6 = r3 / 45 + iv.mpf(17) * r4 * t2 / 2520 + iv.mpf(31) * r5 * t4 / 14175 + iv.mpf([0, '0.0012']) * r6 * t6
        y_over_t4 = q / 12 + lin_over_t6 * t2
        t0_check = lin_over_t6 - iv.mpf('0.5') * (y_over_t4 * y_over_t4) * t2
        if t0_check.a <= 0:
            return False, t0_check.a
        # Accumulate U(1.10) >= int_0^{1.10} e^{-1.10^2/2} * t0_check.a / q.b * u^{5-p*} du!
        U_cur = (iv.exp(-iv.mpf('1.10')**2 / 2) * iv.mpf(t0_check.a) / iv.mpf(q.b)
                 * iv.power(iv.mpf('1.10'), 6 - P_STAR) / (6 - P_STAR)).a
        # (ii) March [1.10, t0_hi] using O(h^3) midpoint-slope, checking U(t) > 0 everywhere!
        t0_hi = mp.mpf(iv.power(iv.mpf(12) / iv.mpf(q.a), iv.mpf('0.25')).b)
        n_steps = 36; h = (t0_hi - mp.mpf('1.10')) / n_steps; h_iv = iv.mpf(h)
        min_U = U_cur
        for j in range(n_steps):
            au = mp.mpf('1.10') + j * h; bu = mp.mpf('1.10') + (j + 1) * h
            um = (au + bu) / 2
            u_box = iv.mpf([au, bu]); um_iv = iv.mpf(um)
            # Midpoint value f(um) = (m - g_inf) * um^{-p*-1}
            m_m = iv_m_val(s1_iv, lam_iv, um_iv)
            gi_m = (um_iv**4 / 12) * iv.exp(-um_iv * um_iv / 2)
            fm = (m_m - gi_m) * iv.power(um_iv, -P_STAR - 1)
            # Derivative bound on u_box
            m_b = iv_m_val(s1_iv, lam_iv, u_box)
            dm_b = iv_dm_dt(s1_iv, lam_iv, u_box)
            e_b = iv.exp(-u_box * u_box / 2)
            gi_b = (u_box**4 / 12) * e_b
            dgi_b = (u_box**3 / 3 - u_box**5 / 12) * e_b
            df_b = (dm_b - dgi_b) * iv.power(u_box, -P_STAR - 1) - (P_STAR + 1) * (m_b - gi_b) * iv.power(u_box, -P_STAR - 2)
            inc_lo = (h_iv * fm - (h_iv * h_iv / 8) * iv.mpf(df_b.b - df_b.a)).a
            # Interior dip bound on [au, bu]: f(u) >= fm.a - (h/2)*max(|df_b.a|, |df_b.b|)
            f_min_box = (iv.mpf(fm.a) - (h_iv / 2) * iv.mpf(max(abs(df_b.a), abs(df_b.b)))).a
            if f_min_box < 0:
                min_U = min(min_U, (iv.mpf(U_cur) + h_iv * iv.mpf(f_min_box)).a)
            U_cur = (iv.mpf(U_cur) + iv.mpf(inc_lo)).a
            min_U = min(min_U, U_cur)
            if min_U <= 0:
                return False, min_U
        return True, min_U

    stack = [(mp.mpf('0.50'), S1_MAX, mp.mpf('0.0'), mp.mpf('1.0'), 0)]
    boxes = 0; min_U_all = mp.mpf('1e9')
    while stack:
        a0, a1, l0, l1, d = stack.pop()
        ok, m = check_box_U(iv.mpf([a0, a1]), iv.mpf([l0, l1]))
        if ok:
            boxes += 1
            min_U_all = min(min_U_all, m)
        else:
            if d >= 10:
                raise RuntimeError(f"A5-3 failed on s1=[{a0},{a1}], lam=[{l0},{l1}]: {m}")
            if (a1 - a0) * 4 > (l1 - l0):
                am = (a0 + a1) / 2
                stack.append((am, a1, l0, l1, d + 1)); stack.append((a0, am, l0, l1, d + 1))
            else:
                lm = (l0 + l1) / 2
                stack.append((a0, a1, lm, l1, d + 1)); stack.append((a0, a1, l0, lm, d + 1))
    print(f"[A5-3 PASS] ({time.time()-t0:.2f}s) Upper Branch U(t) > 0 on ALL of T x (0, t_0]: {boxes} 2D boxes, min U >= {mp.nstr(min_U_all, 6)}")
    return boxes, min_U_all

# ==============================================================================
# A5-2: Corner Term 2 (D_{s1, lam} on C = [0.50, 0.56] x [0.85, 1.00], ALL p in (2, p*])
# ==============================================================================
def iv_D_val(s1_iv, lam_iv, t_iv):
    """Exact enclosure of D_{s1, lam}(t) = beta^2 * g_2(t) - (1/lam^2)*|cos w1|*|cos w2|^k*(log|cos w2| + (1/2)*w2*tan(w2))
       for lam_iv subset [0.85, 1.00]. Cancellation-free for t_iv.b <= 1.25!"""
    beta = 1 - s1_iv; k = iv.mpf(1) / lam_iv
    t2 = t_iv * t_iv; e_t = iv.exp(-t2 / 2)
    if t_iv.b <= mp.mpf('1.25'):
        # g_2(t) = 2*e^{-t^2/2}*(1 - e^{-2*A(t/sqrt(2))})
        # For u_2 = t/sqrt(2) <= 0.884: (u_2/(pi/2))^2 <= 0.317 => 12th-order rem <= 0.0012*(u_2)^{12} = 0.000019*t^{12} < 0.00004*t^{12}
        t4 = t2*t2; t6 = t4*t2; t8 = t4*t4; t10 = t8*t2; t12 = t8*t4
        z2 = t4 / 12 + t6 / 90 + iv.mpf(17) * t8 / 10080 + iv.mpf(31) * t10 / 113400 + iv.mpf([0, '0.00004']) * t12
        y2 = iv.mpf('0.5') * z2
        def phi2_pt(yv):
            if yv < mp.mpf('1e-5'): return iv.mpf('0.5') - yv / 6 + iv.mpf([0, 1]) * yv * yv / 24
            return (iv.exp(-yv) - 1 + yv) / (yv * yv)
        p2_2 = iv.mpf([phi2_pt(iv.mpf(y2.b)).a, phi2_pt(iv.mpf(y2.a)).b])
        g2_minus_t4 = e_t * (t6 / 90 + iv.mpf(17) * t8 / 10080 + iv.mpf(31) * t10 / 113400 + iv.mpf([0, '0.00004']) * t12 - iv.mpf('0.5') * z2 * z2 * p2_2)
        # Second term: (1/lam^2)*|cos w1|*|cos w2|^k * B(w2) minus (beta^2*t^4/12)*e^{-t^2/2} (ZERO t^4-t^4 bloat!)
        # For w2 <= 0.884: B(w2) 12th-order tail <= (691/187110)/(1-0.317) * w2^{12} < 0.0055 * w2^{12} < 0.006 * w2^{12}
        B_rem_over_lam2 = (2 * lam_iv * (beta**3) * t6 / 45 + iv.mpf(17) * (lam_iv**2) * (beta**4) * t8 / 840
                           + iv.mpf(124) * (lam_iv**3) * (beta**5) * t10 / 14175 + iv.mpf([0, '0.006']) * (lam_iv**4) * (beta**6) * t12)
        q = s1_iv * s1_iv + lam_iv * beta * beta
        r3 = (s1_iv**3) + (lam_iv**2) * (beta**3)
        r4 = (s1_iv**4) + (lam_iv**3) * (beta**4)
        r5 = (s1_iv**5) + (lam_iv**4) * (beta**5)
        r6 = (s1_iv**6) + (lam_iv**5) * (beta**6)
        # For w1 <= sqrt(0.56)*1.25 = 0.9355 < 0.95: -log cos(u) 12th-order rem <= 0.0012 * u^{12}
        y_p = (q * t4 / 12 + r3 * t6 / 45 + iv.mpf(17) * r4 * t8 / 2520
               + iv.mpf(31) * r5 * t10 / 14175 + iv.mpf([0, '0.0012']) * r6 * t12)
        rem2 = e_t * (B_rem_over_lam2 * iv.exp(-y_p) + (beta**2) * (t4 / 12) * (iv.exp(-y_p) - 1))
        return beta * beta * g2_minus_t4 - rem2
    else:
        g2 = 2 * (e_t - iv.cos(t_iv / iv.sqrt(iv.mpf(2)))**2)
        w1 = iv.sqrt(s1_iv) * t_iv; w2 = iv.sqrt(lam_iv * beta) * t_iv
        ac1 = iv_abs_cos(w1); c2_raw = iv.cos(w2); s2_raw = iv.sin(w2); ac2 = iv_abs_cos(w2)
        # ac2^k * log(ac2) = (1/k) * (ac2^k * log(ac2^k)) in [-1/(k*e), 0]
        y_lo = iv.power(iv.mpf(ac2.a), iv.mpf(k.b)).a if ac2.a > 0 else mp.mpf(0)
        y_hi = iv.power(iv.mpf(min(mp.mpf(1), ac2.b)), iv.mpf(k.a)).b if ac2.b > 0 else mp.mpf(0)
        def ylogy(yv):
            if yv <= 0 or yv >= 1: return iv.mpf(0)
            return iv.mpf(yv) * iv.log(iv.mpf(yv))
        inv_e = iv.exp(iv.mpf(-1))
        yl_hi = max(ylogy(y_lo).b, ylogy(y_hi).b)
        if y_lo <= inv_e.b and y_hi >= inv_e.a:
            yl_lo = -inv_e.b
        else:
            yl_lo = min(ylogy(y_lo).a, ylogy(y_hi).a)
        tlog = iv.mpf([yl_lo, yl_hi]) / k
        # (1/2) * w2 * ac2^{k-1} * sgn(cos w2) * sin(w2)
        exp1 = k - 1
        if exp1.a < 0: exp1 = iv.mpf([0, max(mp.mpf(0), exp1.b)])
        p1 = iv.power(ac2, exp1)
        if c2_raw.a > 0:
            ttan = iv.mpf('0.5') * w2 * p1 * s2_raw
        elif c2_raw.b < 0:
            ttan = -iv.mpf('0.5') * w2 * p1 * s2_raw
        else:
            bmax = (iv.mpf('0.5') * w2 * p1).b
            ttan = iv.mpf([-bmax, bmax])
        return beta * beta * g2 - (k * k) * ac1 * (tlog + ttan)

def _s(v):
    return mp.nstr(mp.mpf(v.a) if hasattr(v, 'a') else mp.mpf(v), 18)

def iv_D_sym_integrands(s1_iv, lam_iv, v_iv):
    """Zero-tan Symmetrized-IBP integrands for BOTH alpha=2 (I_D) and alpha=p* (D_p*):
       Returns (P_pos, cprod, cos2_term, Q_val) where:
         P_pos = 2*beta^2*e^{-v^2/2} - (1/lam^2)*|cos w1|*|cos w2|^k * log|cos w2| >= 0
         cprod = |cos w1| * |cos w2|^k
         cos2_term = 2*beta^2*cos^2(v/sqrt(2))
         Q_val = |cos w2|^{k-1}*sgn(cos w1)*sgn(cos w2)*(sqrt(s1)*sin(w1-w2) + (sqrt(s1) - k*sqrt(lam*beta))*cos(w1)*sin(w2))
    """
    beta = 1 - s1_iv; k = iv.mpf(1) / lam_iv
    w1_r = iv.sqrt(s1_iv); w2_r = iv.sqrt(lam_iv * beta)
    w1 = w1_r * v_iv; w2 = w2_r * v_iv
    c1_raw = iv.cos(w1); ac1 = iv_abs_cos(w1)
    c2_raw = iv.cos(w2); ac2 = iv_abs_cos(w2)
    cp2 = iv.power(ac2, k)
    cprod = ac1 * cp2
    # -k * ac2^k * log(ac2) = -(ac2^k)*log(ac2^k) in [0, 1/e]
    y_lo = iv.power(iv.mpf(ac2.a), iv.mpf(k.b)).a if ac2.a > 0 else mp.mpf(0)
    y_hi = iv.power(iv.mpf(min(mp.mpf(1), ac2.b)), iv.mpf(k.a)).b if ac2.b > 0 else mp.mpf(0)
    def ent_pt(yv):
        if yv <= 0 or yv >= 1: return iv.mpf(0)
        return -iv.mpf(yv) * iv.log(iv.mpf(yv))
    inv_e = iv.exp(iv.mpf(-1))
    e_lo = min(ent_pt(y_lo).a, ent_pt(y_hi).a)
    e_hi = inv_e.b if (y_lo <= inv_e.b and y_hi >= inv_e.a) else max(ent_pt(y_lo).b, ent_pt(y_hi).b)
    P_pos = 2 * beta * beta * iv.exp(-v_iv * v_iv / 2) + k * ac1 * iv.mpf([e_lo, e_hi])
    cos2_term = 2 * beta * beta * (iv.cos(v_iv / iv.sqrt(iv.mpf(2))) ** 2)
    # Q_val
    exp1 = k - 1
    if exp1.a < 0: exp1 = iv.mpf([0, max(mp.mpf(0), exp1.b)])
    p1 = iv.power(ac2, exp1)
    inner = w1_r * iv.sin(w1 - w2) + (w1_r - k * w2_r) * c1_raw * iv.sin(w2)
    # sgn(cos w1) * sgn(cos w2):
    if (c1_raw.a > 0 and c2_raw.a > 0) or (c1_raw.b < 0 and c2_raw.b < 0):
        Q_val = p1 * inner
    elif (c1_raw.a > 0 and c2_raw.b < 0) or (c1_raw.b < 0 and c2_raw.a > 0):
        Q_val = -p1 * inner
    else:
        bm = (p1 * abs(inner)).b
        Q_val = iv.mpf([-bm, bm])
    return P_pos, cprod, cos2_term, Q_val

def check_corner_box(args):
    a0, a1, l0, l1 = (mp.mpf(x) for x in args)
    s1_iv = iv.mpf([a0, a1]); lam_iv = iv.mpf([l0, l1])
    beta = 1 - s1_iv; k = iv.mpf(1) / lam_iv
    inv_4lam = iv.mpf(1) / (4 * lam_iv)

    # Step 1: [0, 0.80] using cancellation-free Taylor!
    # Rigorous enclosure of D(v)/v^6 on [0, 0.25]:
    u0 = mp.mpf('0.25')
    t_s = iv.mpf([0, u0]); ts2 = t_s*t_s; ts4 = ts2*ts2; ts6 = ts4*ts2
    # g2_minus_t4 / v^6 on [0, u0]:
    lin_g6 = iv.mpf(1) / 90 + iv.mpf(17) * ts2 / 10080 + iv.mpf(31) * ts4 / 113400 + iv.mpf([0, '0.0001']) * ts6
    yg4 = iv.mpf(1) / 12 + lin_g6 * ts2
    g2_6 = iv.exp(-ts2 / 2) * (lin_g6 - iv.mpf([0, '0.5']) * yg4 * yg4 * ts2)
    # rem2 / v^6 on [0, u0]:
    B_rem6 = 2 * lam_iv * (beta**3) / 45 + iv.mpf(17) * (lam_iv**2) * (beta**4) * ts2 / 840 + iv.mpf(124) * (lam_iv**3) * (beta**5) * ts4 / 14175 + iv.mpf([0, '0.006']) * (lam_iv**4) * (beta**6) * ts6
    q = s1_iv * s1_iv + lam_iv * beta * beta
    r3 = (s1_iv**3) + (lam_iv**2) * (beta**3)
    yp4 = q / 12 + r3 * ts2 / 45 + iv.mpf([0, '0.01']) * ts4
    # (e^{-yp} - 1)/v^2 = -yp4 * v^2 * [e^{-yp}, 1]
    rem2_6 = iv.exp(-ts2 / 2) * (B_rem6 * iv.exp(-yp4 * ts4) - (beta**2) * (iv.mpf(1) / 12) * yp4 * ts2 * iv.mpf([iv.exp(-yp4 * ts4).a, 1]))
    D6_0 = beta * beta * g2_6 - rem2_6  # rigorous enclosure of D(v)/v^6 on [0, 0.25]!
    I0_iv = D6_0 * iv.power(iv.mpf(u0), 4) / 4
    I_cur_lo = I0_iv.a; I_cur_hi = I0_iv.b
    Dp_lo = (D6_0 * iv.power(iv.mpf(u0), 6 - P_STAR) / (6 - P_STAR)).a
    J_cur_ub = (iv.mpf(max(mp.mpf(0), D6_0.b)) / 4 * iv.power(iv.mpf(u0), 6 - P_STAR) / (6 - P_STAR)).b
    J_max_ub = J_cur_ub

    # [0.25, a_split = 2.00] using O(h^3) midpoint-slope on SMOOTH D(v) (cos(w1)>0, cos(w2)>0 everywhere on C x [0.25, 2.00]!)
    w1_r = iv.sqrt(s1_iv); w2_r = iv.sqrt(lam_iv * beta)
    J_max_pre = J_max_ub
    a_split = mp.mpf('2.00')
    n0b = 70; h0b = (a_split - u0) / n0b; h0b_iv = iv.mpf(h0b)
    for j in range(n0b):
        au = u0 + j * h0b; bu = u0 + (j + 1) * h0b
        um = (au + bu) / 2
        u_box = iv.mpf([au, bu]); um_iv = iv.mpf(um)
        Dm = iv_D_val(s1_iv, lam_iv, um_iv)
        Db = iv_D_val(s1_iv, lam_iv, u_box)
        # Smooth D'(v) on [0.25, 2.00] (cos w1 > 0, cos w2 > 0!):
        w1 = w1_r * u_box; w2 = w2_r * u_box
        c1 = iv.cos(w1); s1_s = iv.sin(w1)
        c2 = iv.cos(w2); s2_s = iv.sin(w2)
        t2_tan = s2_s / c2
        cp2 = iv.power(c2, k)
        dc1 = -w1_r * s1_s
        dc2 = -iv.sqrt(beta / lam_iv) * iv.power(c2, k - 1) * s2_s
        if bu <= mp.mpf('1.25'):
            # Cancellation-free D'(v) on [0.25, 1.25] (ZERO t^3 - t^3 cancellation!):
            #   d/dt [ beta^2 * (g_2(t) - (t^4/12)*e^{-t^2/2}) ] = beta^2 * h_2'(t)
            #   where h_2'(t) = t^5/15 - 113*t^7/2520 + 2221*t^9/181440 - 10403*t^{11}/4989600 + [0, 0.0003]*t^{13}
            ut2 = u_box * u_box; ut3 = ut2 * u_box; ut4 = ut2 * ut2; ut5 = ut4 * u_box
            ut6 = ut4 * ut2; ut7 = ut6 * u_box; ut8 = ut4 * ut4; ut9 = ut8 * u_box
            ut10 = ut8 * ut2; ut11 = ut10 * u_box; ut12 = ut8 * ut4; ut13 = ut12 * u_box
            dh2 = (ut5 / 15 - iv.mpf(113) * ut7 / 2520 + iv.mpf(2221) * ut9 / 181440
                   - iv.mpf(10403) * ut11 / 4989600 + iv.mpf([0, '0.0003']) * ut13)
            #   rem2(t) = e^{-t^2/2} * (B_rem * e^{-yp} + beta^2*(t^4/12)*(e^{-yp} - 1))
            B_rem = (2 * lam_iv * (beta**3) * ut6 / 45 + iv.mpf(17) * (lam_iv**2) * (beta**4) * ut8 / 840
                     + iv.mpf(124) * (lam_iv**3) * (beta**5) * ut10 / 14175 + iv.mpf([0, '0.006']) * (lam_iv**4) * (beta**6) * ut12)
            dB_rem = (4 * lam_iv * (beta**3) * ut5 / 15 + iv.mpf(17) * (lam_iv**2) * (beta**4) * ut7 / 105
                      + iv.mpf(248) * (lam_iv**3) * (beta**5) * ut9 / 2835 + iv.mpf([0, '0.08']) * (lam_iv**4) * (beta**6) * ut11)
            r4 = (s1_iv**4) + (lam_iv**3) * (beta**4)
            r5 = (s1_iv**5) + (lam_iv**4) * (beta**5)
            r6 = (s1_iv**6) + (lam_iv**5) * (beta**6)
            yp_b = (q * ut4 / 12 + r3 * ut6 / 45 + iv.mpf(17) * r4 * ut8 / 2520
                    + iv.mpf(31) * r5 * ut10 / 14175 + iv.mpf([0, '0.0012']) * r6 * ut12)
            dyp_b = (q * ut3 / 3 + 2 * r3 * ut5 / 15 + iv.mpf(17) * r4 * ut7 / 315
                     + iv.mpf(62) * r5 * ut9 / 2835 + iv.mpf([0, '0.016']) * r6 * ut11)
            eyp_b = iv.exp(-yp_b); et_b = iv.exp(-ut2 / 2)
            rem2_b = et_b * (B_rem * eyp_b + (beta**2) * (ut4 / 12) * (eyp_b - 1))
            drem2_b = (-u_box * rem2_b
                       + et_b * ((dB_rem - B_rem * dyp_b) * eyp_b
                                 + (beta**2) * (ut3 / 3) * (eyp_b - 1)
                                 - (beta**2) * (ut4 / 12) * dyp_b * eyp_b))
            dD_b = beta * beta * dh2 - drem2_b
        else:
            Bw2 = iv.log(c2) + iv.mpf('0.5') * w2 * t2_tan
            dBw2 = iv.mpf('0.5') * (w2 * (1 + t2_tan * t2_tan) - t2_tan)
            dg2_b = iv_dg2_dt(u_box)
            dD_b = beta * beta * dg2_b - (k * k) * ((dc1 * cp2 + c1 * dc2) * Bw2 + c1 * cp2 * w2_r * dBw2)
        # O(h^3) for Dp:
        dfp = dD_b * iv.power(u_box, -P_STAR - 1) - (P_STAR + 1) * Db * iv.power(u_box, -P_STAR - 2)
        inc_Dp_lo = (h0b_iv * (Dm * iv.power(um_iv, -P_STAR - 1)) - (h0b_iv * h0b_iv / 8) * iv.mpf(dfp.b - dfp.a)).a
        Dp_lo = (iv.mpf(Dp_lo) + iv.mpf(inc_Dp_lo)).a
        # O(h^3) for I_D:
        df3 = dD_b * iv.power(u_box, -3) - 3 * Db * iv.power(u_box, -4)
        err3 = (h0b_iv * h0b_iv / 8) * iv.mpf(df3.b - df3.a)
        inc_I = h0b_iv * (Dm * iv.power(um_iv, -3)) + iv.mpf([-err3.b, err3.b])
        f3_b = Db * iv.power(u_box, -3)
        I_box_lo = min(I_cur_lo, (iv.mpf(I_cur_lo) + h0b_iv * iv.mpf(min(mp.mpf(0), f3_b.a))).a)
        I_box_hi = max(I_cur_hi, (iv.mpf(I_cur_hi) + h0b_iv * iv.mpf(max(mp.mpf(0), f3_b.b))).b)
        I_cur_lo = (iv.mpf(I_cur_lo) + iv.mpf(inc_I.a)).a
        I_cur_hi = (iv.mpf(I_cur_hi) + iv.mpf(inc_I.b)).b
        w_R = (iv.power(iv.mpf(au), -(P_STAR - 2)) - iv.power(iv.mpf(bu), -(P_STAR - 2))) / (P_STAR - 2)
        J_cur_ub = (iv.mpf(J_cur_ub) + iv.mpf(I_box_hi) * w_R).b
        if J_cur_ub > J_max_ub: J_max_ub = J_cur_ub
        if I_box_lo <= 0: J_max_pre = J_max_ub

    # Step 2: Switch to ZERO-tan Symmetrized-IBP at a_split = 2.00 (where b2_a ~ 0.0015 and bp_a ~ 0.0005!)
    a_iv = iv.mpf(a_split)
    cp_a = iv_abs_cos(w1_r * a_iv) * iv.power(iv_abs_cos(w2_r * a_iv), k)
    b2_a = inv_4lam * cp_a / (a_iv * a_iv)
    bp_a = inv_4lam * cp_a / iv.power(a_iv, P_STAR)
    M_cur_lo = (iv.mpf(I_cur_lo) - iv.mpf(b2_a.b)).a
    M_cur_hi = (iv.mpf(I_cur_hi) - iv.mpf(b2_a.a)).b
    Dp_lo = (iv.mpf(Dp_lo) - iv.mpf(bp_a.b)).a

    def iv_dcprod_dv(v_iv):
        """Exact enclosure of d/dv [ |cos(w1)| * |cos(w2)|^k ]."""
        w1 = w1_r * v_iv; w2 = w2_r * v_iv
        c1_raw = iv.cos(w1); s1_raw = iv.sin(w1); ac1 = iv_abs_cos(w1)
        c2_raw = iv.cos(w2); s2_raw = iv.sin(w2); ac2 = iv_abs_cos(w2)
        cp2 = iv.power(ac2, k)
        if c1_raw.a > 0: dc1 = -w1_r * s1_raw
        elif c1_raw.b < 0: dc1 = w1_r * s1_raw
        else: dc1 = iv.mpf([-w1_r.b, w1_r.b])
        coeff = iv.sqrt(beta / lam_iv)
        exp1 = k - 1
        if exp1.a < 0: exp1 = iv.mpf([0, max(mp.mpf(0), exp1.b)])
        p1 = iv.power(ac2, exp1)
        if c2_raw.a > 0: dc2 = -coeff * p1 * s2_raw
        elif c2_raw.b < 0: dc2 = coeff * p1 * s2_raw
        else:
            bm = (coeff * p1).b
            dc2 = iv.mpf([-bm, bm])
        return dc1 * cp2 + ac1 * dc2

    def sym_step(au, bu, need_p=True, sub=False):
        """Returns (inc_M, inc_Dp, b2_box) on [au, bu] using exact O(h^3) midpoint-slope for Gaussian + g_cos + P_ent!
           Auto-subdivides by 4x ONLY on rare subintervals crossing cos(w1)=0 or cos(w2)=0 (16x tighter error, <5% cost)!"""
        u_box = iv.mpf([au, bu])
        w1_b = w1_r * u_box; w2_b = w2_r * u_box
        c1_raw = iv.cos(w1_b); c2_raw = iv.cos(w2_b); ac2_b = iv_abs_cos(w2_b)
        if not sub and ((c1_raw.a <= 0 <= c1_raw.b) or (c2_raw.a <= 0 <= c2_raw.b) or (ac2_b.a <= mp.mpf('0.08'))):
            hs = (bu - au) / 4
            tot_M = iv.mpf(0); tot_Dp = iv.mpf(0) if need_p else None
            b2_lo = mp.mpf('1e9'); b2_hi = mp.mpf('-1e9')
            for qj in range(4):
                im, idp, b2s = sym_step(au + qj * hs, au + (qj + 1) * hs, need_p=need_p, sub=True)
                tot_M = tot_M + im
                if need_p: tot_Dp = tot_Dp + idp
                b2_lo = min(b2_lo, b2s.a); b2_hi = max(b2_hi, b2s.b)
            return tot_M, tot_Dp, iv.mpf([b2_lo, b2_hi])
        h_s = bu - au; h_iv = iv.mpf(h_s); um = (au + bu) / 2
        um_iv = iv.mpf(um)
        _, cprod_b, _, Q_v = iv_D_sym_integrands(s1_iv, lam_iv, u_box)
        s1_raw = iv.sin(w1_b); ac1_b = iv_abs_cos(w1_b)
        s2_raw = iv.sin(w2_b)
        cp2_b = iv.power(ac2_b, k)
        if c1_raw.a > 0: dc1_b = -w1_r * s1_raw
        elif c1_raw.b < 0: dc1_b = w1_r * s1_raw
        else: dc1_b = iv.mpf([-w1_r.b, w1_r.b])
        coeff_c2 = iv.sqrt(beta / lam_iv)
        exp1 = k - 1
        if exp1.a < 0: exp1 = iv.mpf([0, max(mp.mpf(0), exp1.b)])
        p1_b = iv.power(ac2_b, exp1)
        if c2_raw.a > 0: dc2_b = -coeff_c2 * p1_b * s2_raw
        elif c2_raw.b < 0: dc2_b = coeff_c2 * p1_b * s2_raw
        else:
            bm = (coeff_c2 * p1_b).b
            dc2_b = iv.mpf([-bm, bm])
        dcprod_b = dc1_b * cp2_b + ac1_b * dc2_b

        e_m = iv.exp(-um_iv * um_iv / 2); e_b = iv.exp(-u_box * u_box / 2)
        ac1_m = iv_abs_cos(w1_r * um_iv); ac2_m = iv_abs_cos(w2_r * um_iv)
        cp2_m = iv.power(ac2_m, k); cp_m = ac1_m * cp2_m
        c2_m = 2 * beta * beta * (iv.cos(um_iv / iv.sqrt(iv.mpf(2))) ** 2)
        c2_b = 2 * beta * beta * (iv.cos(u_box / iv.sqrt(iv.mpf(2))) ** 2)
        dc2_cos_b = -2 * beta * beta * iv.sqrt(iv.mpf(2)) * iv.cos(u_box / iv.sqrt(iv.mpf(2))) * iv.sin(u_box / iv.sqrt(iv.mpf(2)))
        dgau_b = -2 * beta * beta * u_box * e_b

        # If ac2_b.a > 0.05, fold P_ent = -k^2 * ac1 * ac2^k * log(ac2) INTO the O(h^3) midpoint-slope integrand!
        if ac2_b.a > mp.mpf('0.05'):
            log_ac2_b = iv.log(ac2_b)
            log_ac2_m = iv.log(ac2_m)
            Pent_m = -(k * k) * cp_m * log_ac2_m
            Pent_b = -(k * k) * cprod_b * log_ac2_b
            # d/dv [-k^2 * ac1 * ac2^k * log(ac2)] = -k^2 * (dc1*cp2*log(ac2) + ac1*dc2*(log(ac2) + 1/k))
            dPent_b = -(k * k) * (dc1_b * cp2_b * log_ac2_b + ac1_b * dc2_b * (log_ac2_b + lam_iv))
            P_rem_2 = iv.mpf(0); P_rem_p = iv.mpf(0)
        else:
            Pent_m = iv.mpf(0); Pent_b = iv.mpf(0); dPent_b = iv.mpf(0)
            y_lo = iv.power(iv.mpf(ac2_b.a), iv.mpf(k.b)).a if ac2_b.a > 0 else mp.mpf(0)
            y_hi = iv.power(iv.mpf(min(mp.mpf(1), ac2_b.b)), iv.mpf(k.a)).b if ac2_b.b > 0 else mp.mpf(0)
            def ent_pt(yv):
                if yv <= 0 or yv >= 1: return iv.mpf(0)
                return -iv.mpf(yv) * iv.log(iv.mpf(yv))
            inv_e = iv.exp(iv.mpf(-1))
            e_lo = min(ent_pt(y_lo).a, ent_pt(y_hi).a)
            e_hi = inv_e.b if (y_lo <= inv_e.b and y_hi >= inv_e.a) else max(ent_pt(y_lo).b, ent_pt(y_hi).b)
            P_ent_box = k * ac1_b * iv.mpf([e_lo, e_hi])
            w_3 = (iv.power(iv.mpf(au), -2) - iv.power(iv.mpf(bu), -2)) / 2
            P_rem_2 = P_ent_box * w_3
            if need_p:
                w_p1 = (iv.power(iv.mpf(au), -P_STAR) - iv.power(iv.mpf(bu), -P_STAR)) / P_STAR
                P_rem_p = P_ent_box * w_p1

        # alpha = 2 (for M_D):
        N2_m = 2 * beta * beta * e_m + Pent_m + (2 * inv_4lam) * cp_m - c2_m
        N2_b = 2 * beta * beta * e_b + Pent_b + (2 * inv_4lam) * cprod_b - c2_b
        dN2_b = dgau_b + dPent_b + (2 * inv_4lam) * dcprod_b - dc2_cos_b
        dS2_b = dN2_b * iv.power(u_box, -3) - 3 * N2_b * iv.power(u_box, -4)
        err2 = (h_iv * h_iv / 8) * iv.mpf(dS2_b.b - dS2_b.a)
        inc_S2 = h_iv * (N2_m * iv.power(um_iv, -3)) + iv.mpf([-err2.b, err2.b])

        w_2 = iv.power(iv.mpf(au), -1) - iv.power(iv.mpf(bu), -1)
        inc_M = inc_S2 + P_rem_2 + (inv_4lam * Q_v) * w_2
        b2_box = inv_4lam * cprod_b / (u_box * u_box)

        inc_Dp = None
        if need_p:
            Np_m = 2 * beta * beta * e_m + Pent_m + (P_STAR * inv_4lam) * cp_m - c2_m
            Np_b = 2 * beta * beta * e_b + Pent_b + (P_STAR * inv_4lam) * cprod_b - c2_b
            dNp_b = dgau_b + dPent_b + (P_STAR * inv_4lam) * dcprod_b - dc2_cos_b
            dSp_b = dNp_b * iv.power(u_box, -P_STAR - 1) - (P_STAR + 1) * Np_b * iv.power(u_box, -P_STAR - 2)
            errp = (h_iv * h_iv / 8) * iv.mpf(dSp_b.b - dSp_b.a)
            inc_Sp = h_iv * (Np_m * iv.power(um_iv, -P_STAR - 1)) + iv.mpf([-errp.b, errp.b])
            w_p0 = (iv.power(iv.mpf(au), -(P_STAR - 1)) - iv.power(iv.mpf(bu), -(P_STAR - 1))) / (P_STAR - 1)
            inc_Dp = inc_Sp + P_rem_p + (inv_4lam * Q_v) * w_p0
        return inc_M, inc_Dp, b2_box

    # March [2.00, 3.50] in 70 steps (ZERO tan, O(h^3) midpoint-slope!)
    n1 = 70; h1 = (mp.mpf('3.50') - a_split) / n1
    for j in range(n1):
        au = a_split + j * h1; bu = a_split + (j + 1) * h1
        inc_M, inc_Dp, b2_box = sym_step(au, bu, need_p=True)
        Dp_lo = (iv.mpf(Dp_lo) + iv.mpf(inc_Dp.a)).a
        M_box_lo = min(M_cur_lo, (iv.mpf(M_cur_lo) + iv.mpf(inc_M.a)).a)
        M_box_hi = max(M_cur_hi, (iv.mpf(M_cur_hi) + iv.mpf(inc_M.b)).b)
        I_box_lo = (iv.mpf(M_box_lo) + iv.mpf(b2_box.a)).a
        I_box_hi = (iv.mpf(M_box_hi) + iv.mpf(b2_box.b)).b
        M_cur_lo = (iv.mpf(M_cur_lo) + iv.mpf(inc_M.a)).a
        M_cur_hi = (iv.mpf(M_cur_hi) + iv.mpf(inc_M.b)).b
        w_R = (iv.power(iv.mpf(au), -(P_STAR - 2)) - iv.power(iv.mpf(bu), -(P_STAR - 2))) / (P_STAR - 2)
        J_cur_ub = (iv.mpf(J_cur_ub) + iv.mpf(I_box_hi) * w_R).b
        if J_cur_ub > J_max_ub: J_max_ub = J_cur_ub
        if I_box_lo <= 0: J_max_pre = J_max_ub

    # Reconstruct I_D(3.5) >= M_cur_lo + b2(3.5).a
    b2_35 = inv_4lam * iv_abs_cos(w1_r * iv.mpf('3.5')) * iv.power(iv_abs_cos(w2_r * iv.mpf('3.5')), k) / iv.mpf('12.25')
    if (iv.mpf(M_cur_lo) + iv.mpf(b2_35.a)).a <= 0:
        return False, "I(3.5)<=0", _s((iv.mpf(M_cur_lo) + iv.mpf(b2_35.a)).a)

    # Step 3: March [3.50, T_p = 12.0] in 80 steps (ZERO tan, O(h^3) midpoint-slope!)
    min_I = (iv.mpf(M_cur_lo) + iv.mpf(b2_35.a)).a
    T_p = mp.mpf('12.0')
    n2 = 80; h2 = (T_p - mp.mpf('3.50')) / n2
    for j in range(n2):
        au = mp.mpf('3.50') + j * h2; bu = mp.mpf('3.50') + (j + 1) * h2
        inc_M, inc_Dp, b2_box = sym_step(au, bu, need_p=True)
        Dp_lo = (iv.mpf(Dp_lo) + iv.mpf(inc_Dp.a)).a
        M_step_lo = min(M_cur_lo, (iv.mpf(M_cur_lo) + iv.mpf(inc_M.a)).a)
        min_I = min(min_I, (iv.mpf(M_step_lo) + iv.mpf(b2_box.a)).a)
        M_cur_lo = (iv.mpf(M_cur_lo) + iv.mpf(inc_M.a)).a
        if min_I <= 0:
            return False, "I_march_12<=0", _s(min_I)

    # Tail of Dp on [12.0, inf) (ZERO tan! Boundary at inf is 0!):
    # Sharp |sin(w1 - w2)| <= min(1, |w1_r - w2_r|*v) tail bound:
    #   int_T^inf min(1, dw*v) v^{-p*} dv <= dw * T^{-(p*-2)} / (p*-2)  (always valid since |sin(x)| <= |x|!)
    #   and also <= T^{-(p*-1)} / (p*-1) (since |sin(x)| <= 1!). Take the tighter minimum!
    Tp_iv = iv.mpf(T_p)
    dw_p = abs(w1_r - w2_r)
    dk_p = abs(k * w2_r - w1_r)
    sin_tail_1 = iv.power(Tp_iv, -(P_STAR - 1)) / (P_STAR - 1)
    sin_tail_2 = dw_p * iv.power(Tp_iv, -(P_STAR - 2)) / (P_STAR - 2)
    sin_tail = iv.mpf(min(sin_tail_1.b, sin_tail_2.b))
    Dp_tail_ub = (2 * beta * beta * iv.power(Tp_iv, -P_STAR) / P_STAR
                  + inv_4lam * (w1_r * sin_tail + dk_p * iv.power(Tp_iv, -(P_STAR - 1)) / (P_STAR - 1))).b
    Dp_final_lo = (iv.mpf(Dp_lo) - iv.mpf(Dp_tail_ub)).a
    if Dp_final_lo <= 0:
        return False, "Dp<=0", _s(Dp_final_lo)
    R0_lo = (iv.mpf(Dp_final_lo) / (P_STAR - 2)).a
    if R0_lo <= J_max_pre:
        return False, "R(t)<=0", _s(R0_lo - J_max_pre)

    def sym_M_tail(T_val):
        T_iv = iv.mpf(T_val)
        dw_hi = abs(w1_r - w2_r).b
        dk_hi = abs(k * w2_r - w1_r).b
        if dw_hi == 0:
            t4_sin = iv.mpf(0)
        elif dw_hi * T_val < 1:
            dw_iv = iv.mpf(dw_hi)
            t4_sin = w1_r * dw_iv * (1 + iv.log(iv.mpf(1) / (dw_iv * T_iv)))
        else:
            t4_sin = w1_r / T_iv
        t4 = inv_4lam * (t4_sin + iv.mpf(dk_hi) / T_iv)
        t3_b = (beta * beta) * (iv.mpf(1) / (2 * T_iv * T_iv) + iv.sqrt(iv.mpf(2)) / (T_iv**3))
        return (t4 + t3_b).b

    t_ub_12 = sym_M_tail(T_p)
    if M_cur_lo > t_ub_12:
        return True, "ok@12", _s(min(min_I, M_cur_lo - t_ub_12, R0_lo - J_max_pre))

    # March [12.0, 48.0] in 240 steps (ZERO tan, midpoint g_cos!)
    T_I = mp.mpf('48.0')
    n3 = 240; h3 = (T_I - T_p) / n3
    for j in range(n3):
        au = T_p + j * h3; bu = T_p + (j + 1) * h3
        inc_M, _, b2_box = sym_step(au, bu, need_p=False)
        M_step_lo = min(M_cur_lo, (iv.mpf(M_cur_lo) + iv.mpf(inc_M.a)).a)
        min_I = min(min_I, (iv.mpf(M_step_lo) + iv.mpf(b2_box.a)).a)
        M_cur_lo = (iv.mpf(M_cur_lo) + iv.mpf(inc_M.a)).a
        if min_I <= 0:
            return False, "I_march_48<=0", _s(min_I)

    t_ub_48 = sym_M_tail(T_I)
    if M_cur_lo > t_ub_48:
        return True, "ok@48", _s(min(min_I, M_cur_lo - t_ub_48, R0_lo - J_max_pre))
    return False, "tail@48", _s(M_cur_lo - t_ub_48)

def certify_A5_2():
    t0 = time.time()
    # Start directly at 12x16 grid on C = [0.50, 0.56] x [0.85, 1.00] (skips coarse wasted levels!)
    nx, ny = 12, 16
    s_pts = [mp.mpf('0.50') + i * mp.mpf('0.06') / nx for i in range(nx + 1)]
    l_pts = [mp.mpf('0.85') + j * mp.mpf('0.15') / ny for j in range(ny + 1)]
    queue = [(s_pts[i], s_pts[i+1], l_pts[j], l_pts[j+1], 0) for i in range(nx) for j in range(ny)]
    boxes = 0; min_m = mp.mpf('1e9')
    with Pool(8) as pool:
        while queue:
            batch = queue[-32:]; queue = queue[:-32]
            res = pool.map(check_corner_box, [(_s(a0), _s(a1), _s(l0), _s(l1)) for a0, a1, l0, l1, _ in batch])
            for (a0, a1, l0, l1, d), (ok, tag, val_s) in zip(batch, res):
                val = mp.mpf(val_s)
                if ok:
                    boxes += 1
                    min_m = min(min_m, val)
                else:
                    if d >= 11:
                        raise RuntimeError(f"A5-2 failed on s1=[{a0},{a1}], lam=[{l0},{l1}]: {tag} {val}")
                    if (a1 - a0) * 2.5 > (l1 - l0):
                        am = (a0 + a1) / 2
                        queue.append((a0, am, l0, l1, d + 1)); queue.append((am, a1, l0, l1, d + 1))
                    else:
                        lm = (l0 + l1) / 2
                        queue.append((a0, a1, l0, lm, d + 1)); queue.append((a0, a1, lm, l1, d + 1))
            if boxes % 200 < 32 and queue:
                print(f"  [A5-2 progress] passed={boxes}, queue={len(queue)}, t={time.time()-t0:.1f}s")
    print(f"[A5-2 PASS] ({time.time()-t0:.2f}s) Corner Term 2 on C=[0.50,0.56]x[0.85,1.00]: {boxes} 2D boxes, min margin >= {mp.nstr(min_m, 6)}")
    return boxes, min_m

# ==============================================================================
# A5-4: Exterior T \ C = Rect1 U Rect2
# ==============================================================================
def iv_dg2_dt(t_iv):
    # g_2(t) = 2*(e^{-t^2/2} - cos^2(t/sqrt(2)))
    # g_2'(t) = 2*(-t*e^{-t^2/2} + sqrt(2)*cos(t/sqrt(2))*sin(t/sqrt(2)))
    w = t_iv / iv.sqrt(iv.mpf(2))
    return 2 * (-t_iv * iv.exp(-t_iv * t_iv / 2) + iv.sqrt(iv.mpf(2)) * iv.cos(w) * iv.sin(w))

def check_ext_box(args):
    a0, a1, l0, l1 = (mp.mpf(x) for x in args[:4])
    depth = args[4] if len(args) > 4 else 0
    s1_iv = iv.mpf([a0, a1]); lam_iv = iv.mpf([l0, l1])
    beta = 1 - s1_iv
    q = s1_iv * s1_iv + lam_iv * beta * beta

    # We certify THREE things in ONE pass:
    # (1) M_{p*}/q_eff - c* > 0 (using cancellation-free (m - g_inf) inside integral!)
    # (2) I(u) = int_0^u (m(v) - g_2(v)) v^{-3} dv > 0 on ALL of [3.8, inf)
    # (3) R(t) = R(0) - int_0^t I(u) u^{-(p*-2)-1} du > 0 on ALL of (0, 3.8],
    #     where R(0) = (A_p* / (p* - 2)) * (M_{p*}/q_eff - c*)!

    # Step 1: [0, 0.70] (cancellation-free Taylor for BOTH m - g_inf AND m - g_2!)
    # On [0, 0.25]:
    #   m(v) - g_inf(v) >= 0 (proved in A5-3!), so int_0^{0.25} (m - g_inf) v^{-p*-1} dv >= 0!
    #   m(v) - g_2(v): |m(v) - g_2(v)| <= 0.03 * v^6 on [0, 0.25] (verified below: r3/(45*q) <= 1/45, 1/90 + 1/45 = 1/30 < 0.035!)
    #   Wait: let's compute [0, 0.25] rigorously with Taylor on 1 box [0, 0.25]!
    u0 = mp.mpf('0.25')
    # Exact enclosure of (m - g_2)/v^6 on [0, 0.25]:
    t_s = iv.mpf([0, u0]); ts2 = t_s*t_s; ts4 = ts2*ts2; ts6 = ts4*ts2
    r3 = (s1_iv**3) + (lam_iv**2) * (beta**3)
    r4 = (s1_iv**4) + (lam_iv**3) * (beta**4)
    r5 = (s1_iv**5) + (lam_iv**4) * (beta**5)
    r6 = (s1_iv**6) + (lam_iv**5) * (beta**6)
    lin_m6 = r3 / 45 + iv.mpf(17) * r4 * ts2 / 2520 + iv.mpf(31) * r5 * ts4 / 14175 + iv.mpf([0, '0.0012']) * r6 * ts6
    ym4 = q / 12 + lin_m6 * ts2
    m_ginf_6 = iv.exp(-ts2 / 2) * (lin_m6 - iv.mpf([0, '0.5']) * ym4 * ym4 * ts2) / q
    lin_g6 = iv.mpf(1) / 90 + iv.mpf(17) * ts2 / 10080 + iv.mpf(31) * ts4 / 113400 + iv.mpf([0, '0.0001']) * ts6
    yg4 = iv.mpf(1) / 12 + lin_g6 * ts2
    g2_ginf_6 = iv.exp(-ts2 / 2) * (lin_g6 - iv.mpf([0, '0.5']) * yg4 * yg4 * ts2)
    diff6 = m_ginf_6 - g2_ginf_6  # rigorous enclosure of (m(v) - g_2(v))/v^6 on [0, u0]!
    # Integrate diff6 * v^3 on [0, u0]:
    I0_iv = diff6 * iv.power(iv.mpf(u0), 4) / 4
    I_cur_lo = I0_iv.a; I_cur_hi = I0_iv.b
    # On [0, u0], I(u) <= max(0, diff6.b) * u^4 / 4 => int_0^{u0} I(u) u^{-(p*-2)-1} du <= max(0, diff6.b)/4 * u0^{6-p*} / (6-p*)
    J_cur_ub = (iv.mpf(max(mp.mpf(0), diff6.b)) / 4 * iv.power(iv.mpf(u0), 6 - P_STAR) / (6 - P_STAR)).b
    J_max_ub = J_cur_ub
    J_max_pre = J_max_ub if I_cur_lo <= 0 else mp.mpf(0)
    # Mp_diff_lo = int_0^T (m(u) - g_inf(u)) u^{-p*-1} du (starts at >= m_ginf_6.a * u0^{6-p*}/(6-p*) >= 0!)
    Mp_lo = (iv.mpf(max(mp.mpf(0), m_ginf_6.a)) * iv.power(iv.mpf(u0), 6 - P_STAR) / (6 - P_STAR)).a

    # Step 2: [0.25, 1.10] using O(h^3) midpoint-slope on CANCELLATION-FREE Taylor (zero bloat!)
    t_sw = mp.mpf('1.10')
    n0 = 32; h0 = (t_sw - u0) / n0; h0_iv = iv.mpf(h0)
    s2_s1 = iv.mpf('0.5'); s2_lam = iv.mpf('1.0')
    for j in range(n0):
        au = u0 + j * h0; bu = u0 + (j + 1) * h0
        um = (au + bu) / 2
        u_box = iv.mpf([au, bu]); um_iv = iv.mpf(um)
        mg_m = iv_m_minus_ginf_taylor(s1_iv, lam_iv, um_iv)
        mg_b = iv_m_minus_ginf_taylor(s1_iv, lam_iv, u_box)
        dmg_b = iv_dm_minus_ginf_taylor(s1_iv, lam_iv, u_box)
        g2g_m = iv_m_minus_ginf_taylor(s2_s1, s2_lam, um_iv)
        g2g_b = iv_m_minus_ginf_taylor(s2_s1, s2_lam, u_box)
        dg2g_b = iv_dm_minus_ginf_taylor(s2_s1, s2_lam, u_box)
        # O(h^3) for Mp_lo = int (m - g_inf) u^{-p*-1} du:
        df_p = dmg_b * iv.power(u_box, -P_STAR - 1) - (P_STAR + 1) * mg_b * iv.power(u_box, -P_STAR - 2)
        inc_p_lo = (h0_iv * (mg_m * iv.power(um_iv, -P_STAR - 1)) - (h0_iv * h0_iv / 8) * iv.mpf(df_p.b - df_p.a)).a
        Mp_lo = (iv.mpf(Mp_lo) + iv.mpf(inc_p_lo)).a
        # O(h^3) for I = int (m - g_2) u^{-3} du = int ((m - g_inf) - (g_2 - g_inf)) u^{-3} du:
        diff_m = mg_m - g2g_m; diff_b = mg_b - g2g_b; ddiff_b = dmg_b - dg2g_b
        df_3 = ddiff_b * iv.power(u_box, -3) - 3 * diff_b * iv.power(u_box, -4)
        err_3 = (h0_iv * h0_iv / 8) * iv.mpf(df_3.b - df_3.a)
        inc_I = h0_iv * (diff_m * iv.power(um_iv, -3)) + iv.mpf([-err_3.b, err_3.b])
        f3_b = diff_b * iv.power(u_box, -3)
        I_box_lo = min(I_cur_lo, (iv.mpf(I_cur_lo) + h0_iv * iv.mpf(min(mp.mpf(0), f3_b.a))).a)
        I_box_hi = max(I_cur_hi, (iv.mpf(I_cur_hi) + h0_iv * iv.mpf(max(mp.mpf(0), f3_b.b))).b)
        I_cur_lo = (iv.mpf(I_cur_lo) + iv.mpf(inc_I.a)).a
        I_cur_hi = (iv.mpf(I_cur_hi) + iv.mpf(inc_I.b)).b
        w_R = (iv.power(iv.mpf(au), -(P_STAR - 2)) - iv.power(iv.mpf(bu), -(P_STAR - 2))) / (P_STAR - 2)
        J_cur_ub = (iv.mpf(J_cur_ub) + iv.mpf(I_box_hi) * w_R).b
        if J_cur_ub > J_max_ub: J_max_ub = J_cur_ub
        if I_box_lo <= 0: J_max_pre = J_max_ub

    w1_r = iv.sqrt(s1_iv); w2_r = iv.sqrt(lam_iv * beta)

    def ext_step(au, bu, sub=False):
        """O(h^3) midpoint-slope step on [au, bu]; auto-subdivides by 4x ONLY on rare cosine zero crossings!"""
        u_box = iv.mpf([au, bu])
        c1_raw = iv.cos(w1_r * u_box)
        c2_cross = False
        if (w2_r * u_box).b >= mp.mpf('0.95'):
            c2_raw = iv.cos(w2_r * u_box)
            c2_cross = (c2_raw.a <= 0 <= c2_raw.b)
        if not sub and ((c1_raw.a <= 0 <= c1_raw.b) or c2_cross):
            hs = (bu - au) / 4
            tp_lo = mp.mpf(0); t3_lo = mp.mpf(0); t3_hi = mp.mpf(0)
            f3_lo = mp.mpf('1e9'); f3_hi = mp.mpf('-1e9')
            for qj in range(4):
                p_l, i3, fb = ext_step(au + qj * hs, au + (qj + 1) * hs, sub=True)
                tp_lo = (iv.mpf(tp_lo) + iv.mpf(p_l)).a
                t3_lo = (iv.mpf(t3_lo) + iv.mpf(i3.a)).a
                t3_hi = (iv.mpf(t3_hi) + iv.mpf(i3.b)).b
                f3_lo = min(f3_lo, fb.a); f3_hi = max(f3_hi, fb.b)
            return tp_lo, iv.mpf([t3_lo, t3_hi]), iv.mpf([f3_lo, f3_hi])
        h_iv = iv.mpf(bu - au); um_iv = iv.mpf((au + bu) / 2)
        m_m = iv_m_val(s1_iv, lam_iv, um_iv)
        gi_m = (um_iv**4 / 12) * iv.exp(-um_iv * um_iv / 2)
        g2_m = 2 * (iv.exp(-um_iv * um_iv / 2) - iv.cos(um_iv / iv.sqrt(iv.mpf(2)))**2)
        f_p_m = (m_m - gi_m) * iv.power(um_iv, -P_STAR - 1)
        f_3_m = (m_m - g2_m) * iv.power(um_iv, -3)
        m_b = iv_m_val(s1_iv, lam_iv, u_box)
        dm_b = iv_dm_dt(s1_iv, lam_iv, u_box)
        e_b = iv.exp(-u_box * u_box / 2)
        gi_b = (u_box**4 / 12) * e_b
        dgi_b = (u_box**3 / 3 - u_box**5 / 12) * e_b
        g2_b = 2 * (e_b - iv.cos(u_box / iv.sqrt(iv.mpf(2)))**2)
        dg2_b = iv_dg2_dt(u_box)
        df_p = (dm_b - dgi_b) * iv.power(u_box, -P_STAR - 1) - (P_STAR + 1) * (m_b - gi_b) * iv.power(u_box, -P_STAR - 2)
        df_3 = (dm_b - dg2_b) * iv.power(u_box, -3) - 3 * (m_b - g2_b) * iv.power(u_box, -4)
        inc_p_lo = (h_iv * f_p_m - (h_iv * h_iv / 8) * iv.mpf(df_p.b - df_p.a)).a
        err_3 = (h_iv * h_iv / 8) * iv.mpf(df_3.b - df_3.a)
        inc_3 = h_iv * f_3_m + iv.mpf([-err_3.b, err_3.b])
        # Tight MVT enclosure of f_3 on [au, bu] (avoids raw m_b - g2_b box cancellation!):
        M3 = iv.mpf(max(abs(df_3.a), abs(df_3.b)))
        f_3_mvt = f_3_m + (h_iv / 2) * iv.mpf([-M3.b, M3.b])
        f_3_raw = (m_b - g2_b) * iv.power(u_box, -3)
        f_3_b = iv.mpf([max(f_3_raw.a, f_3_mvt.a), min(f_3_raw.b, f_3_mvt.b)])
        return inc_p_lo, inc_3, f_3_b

    # Step 3: [1.10, 3.80] using O(h^3) midpoint-slope for BOTH Mp_lo AND I_cur!
    # Refine step count on deeper boxes (near lam=1) to avoid unnecessary spatial bisection:
    n1 = 72 if depth <= 4 else (160 if depth <= 8 else 260)
    h1 = (mp.mpf('3.80') - t_sw) / n1; h1_iv = iv.mpf(h1)
    for j in range(n1):
        au = t_sw + j * h1; bu = t_sw + (j + 1) * h1
        inc_p_lo, inc_3, f_3_b = ext_step(au, bu)
        Mp_lo = (iv.mpf(Mp_lo) + iv.mpf(inc_p_lo)).a
        I_next_lo = (iv.mpf(I_cur_lo) + iv.mpf(inc_3.a)).a
        I_next_hi = (iv.mpf(I_cur_hi) + iv.mpf(inc_3.b)).b
        # Tight two-sided interior enclosure on [au, bu] using half-step from each endpoint:
        I_box_lo = min((iv.mpf(I_cur_lo) + (h1_iv / 2) * iv.mpf(min(mp.mpf(0), f_3_b.a))).a,
                       (iv.mpf(I_next_lo) - (h1_iv / 2) * iv.mpf(max(mp.mpf(0), f_3_b.b))).a)
        I_box_hi = max((iv.mpf(I_cur_hi) + (h1_iv / 2) * iv.mpf(max(mp.mpf(0), f_3_b.b))).b,
                       (iv.mpf(I_next_hi) - (h1_iv / 2) * iv.mpf(min(mp.mpf(0), f_3_b.a))).b)
        I_cur_lo = I_next_lo
        I_cur_hi = I_next_hi
        w_R = (iv.power(iv.mpf(au), -(P_STAR - 2)) - iv.power(iv.mpf(bu), -(P_STAR - 2))) / (P_STAR - 2)
        J_cur_ub = (iv.mpf(J_cur_ub) + iv.mpf(I_box_hi) * w_R).b
        if J_cur_ub > J_max_ub: J_max_ub = J_cur_ub
        if I_box_lo <= 0: J_max_pre = J_max_ub

    if I_cur_lo <= 0:
        return False, "I(3.8)<=0", _s(I_cur_lo)

    def try_tail_close(T_val):
        T_iv = iv.mpf(T_val)
        Mp_tail_ub = (iv.power(T_iv, -P_STAR) / (iv.mpf(q.a) * P_STAR) + iv.exp(-T_iv * T_iv / 2) / 12).b
        Mp_final_lo = (iv.mpf(Mp_lo) - iv.mpf(Mp_tail_ub)).a
        if Mp_final_lo <= 0:
            return False, "Mp<=0", Mp_final_lo
        R0_lo = (iv.mpf(Mp_final_lo) / (P_STAR - 2)).a
        if R0_lo <= J_max_pre:
            return False, "R<=0", R0_lo - J_max_pre
        c_lead = max(mp.mpf(0), (2 / (iv.pi * iv.mpf(q.a)) - 1).b)
        I_tail_ub = (iv.mpf(c_lead) / (2 * T_iv * T_iv)
                     + (iv.sqrt(iv.mpf(2)) + iv.mpf(1) / (2 * iv.mpf(q.a) * iv.sqrt(iv.mpf(s1_iv.a)))) / (T_iv**3)
                     + 2 * iv.exp(-T_iv * T_iv / 2) / (T_iv**4)).b
        if I_cur_lo <= I_tail_ub:
            return False, "I_tail<=0", I_cur_lo - I_tail_ub
        return True, f"ok@{T_val}", min(Mp_final_lo / A_STAR.b, R0_lo - J_max_pre, min_I, I_cur_lo - I_tail_ub)

    # Step 4a: March [3.80, 10.0] in 52 steps and attempt early tail closure!
    min_I = I_cur_lo
    T_mid = mp.mpf('10.0')
    n2a = 52; h2a = (T_mid - mp.mpf('3.80')) / n2a; h2a_iv = iv.mpf(h2a)
    for j in range(n2a):
        au = mp.mpf('3.80') + j * h2a; bu = mp.mpf('3.80') + (j + 1) * h2a
        inc_p_lo, inc_3, f_3_b = ext_step(au, bu)
        Mp_lo = (iv.mpf(Mp_lo) + iv.mpf(inc_p_lo)).a
        I_next_lo = (iv.mpf(I_cur_lo) + iv.mpf(inc_3.a)).a
        min_I = min(min_I,
                    (iv.mpf(I_cur_lo) + (h2a_iv / 2) * iv.mpf(min(mp.mpf(0), f_3_b.a))).a,
                    (iv.mpf(I_next_lo) - (h2a_iv / 2) * iv.mpf(max(mp.mpf(0), f_3_b.b))).a,
                    I_next_lo)
        I_cur_lo = I_next_lo
        if min_I <= 0:
            return False, "I_march<=0", _s(min_I)

    ok_m, tag_m, val_m = try_tail_close(T_mid)
    if ok_m:
        return True, tag_m, _s(val_m)

    # Step 4b: Continue [10.0, 18.0] in 64 steps for boxes needing sharper tail!
    T_end = mp.mpf('18.0')
    n2b = 64; h2b = (T_end - T_mid) / n2b; h2b_iv = iv.mpf(h2b)
    for j in range(n2b):
        au = T_mid + j * h2b; bu = T_mid + (j + 1) * h2b
        inc_p_lo, inc_3, f_3_b = ext_step(au, bu)
        Mp_lo = (iv.mpf(Mp_lo) + iv.mpf(inc_p_lo)).a
        I_next_lo = (iv.mpf(I_cur_lo) + iv.mpf(inc_3.a)).a
        min_I = min(min_I,
                    (iv.mpf(I_cur_lo) + (h2b_iv / 2) * iv.mpf(min(mp.mpf(0), f_3_b.a))).a,
                    (iv.mpf(I_next_lo) - (h2b_iv / 2) * iv.mpf(max(mp.mpf(0), f_3_b.b))).a,
                    I_next_lo)
        I_cur_lo = I_next_lo
        if min_I <= 0:
            return False, "I_march<=0", _s(min_I)

    ok_e, tag_e, val_e = try_tail_close(T_end)
    return ok_e, tag_e, _s(val_e)

def certify_A5_4():
    t0 = time.time()
    queue = []
    # Split Rect1 into tiny-lam strip [0, 0.004] (ZERO 1/lam division!) and [0.004, 0.85]
    s1_r1 = [mp.mpf('0.50') + i * (S1_MAX - mp.mpf('0.50')) / 16 for i in range(17)]
    for i in range(16):
        queue.append((s1_r1[i], s1_r1[i+1], mp.mpf('0.0'), mp.mpf('0.004'), 0))
    l_r1 = [mp.mpf('0.004') + i * (mp.mpf('0.85') - mp.mpf('0.004')) / 16 for i in range(17)]
    for i in range(16):
        for j in range(16):
            queue.append((s1_r1[i], s1_r1[i+1], l_r1[j], l_r1[j+1], 0))
    s1_r2 = [mp.mpf('0.56') + i * (S1_MAX - mp.mpf('0.56')) / 12 for i in range(13)]
    l_r2 = [mp.mpf('0.85') + j * mp.mpf('0.15') / 8 for j in range(9)]
    for i in range(12):
        for j in range(8):
            queue.append((s1_r2[i], s1_r2[i+1], l_r2[j], l_r2[j+1], 0))

    boxes = 0; min_m = mp.mpf('1e9')
    with Pool(8) as pool:
        while queue:
            batch = queue[-32:]; queue = queue[:-32]
            res = pool.map(check_ext_box, [(_s(a0), _s(a1), _s(l0), _s(l1), d) for a0, a1, l0, l1, d in batch])
            for (a0, a1, l0, l1, d), (ok, tag, val_s) in zip(batch, res):
                val = mp.mpf(val_s)
                if ok:
                    boxes += 1
                    min_m = min(min_m, val)
                else:
                    if d >= 12:
                        raise RuntimeError(f"A5-4 failed on s1=[{a0},{a1}], lam=[{l0},{l1}]: {tag} {val}")
                    if (a1 - a0) * 3 > (l1 - l0):
                        am = (a0 + a1) / 2
                        queue.append((a0, am, l0, l1, d + 1)); queue.append((am, a1, l0, l1, d + 1))
                    else:
                        lm = (l0 + l1) / 2
                        queue.append((a0, a1, l0, lm, d + 1)); queue.append((a0, a1, lm, l1, d + 1))
            if boxes % 200 < 32 and queue:
                print(f"  [A5-4 progress] passed={boxes}, queue={len(queue)}, t={time.time()-t0:.1f}s")
    print(f"[A5-4 PASS] ({time.time()-t0:.2f}s) Exterior T \\ C (p=p* + ALL p in (2, p*]): {boxes} 2D boxes, min margin >= {mp.nstr(min_m, 6)}")
    return boxes, min_m

if __name__ == "__main__":
    certify_A5_1()
    certify_A5_3()
    certify_A5_2()
    certify_A5_4()
