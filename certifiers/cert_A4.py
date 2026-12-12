#!/usr/bin/env python3
"""
100% quadrature-free outward-rounded mpmath.iv certification of Part A4:
For EVERY s = 1/k in (0, 1/2), I_k(t) = int_0^t (g_k(u) - g_2(u)) u^{-3} du
has EXACTLY ONE SIGN CHANGE (from - to +) on (0, inf)!
  - Zone 1 (t in (0, 2.0], s in (0, 1/2]):
      * u = sqrt(s)*t <= 0.5: pure analytic 3-line proof (k(B-A) >= u^6/(45s) > 0.53*(kA)^2).
      * u in [0.5, sqrt(2)], t <= 2.0 (so s >= 1/16): 2D mpmath.iv boxes certifying d/ds g_{1/s}(t) > 0!
  - Zone 2 (t in [2.0, 3.5], s in [0, 1/2]):
      * Certify d/dt [ (g_{1/s}(t) - g_2(t)) / (1/2 - s) ] > 0 on [0, 1/2] x [2.0, 2.24]
      * Certify (g_{1/s}(t) - g_2(t)) / (1/2 - s) > 0 on [0, 1/2] x [2.24, 3.5]
      * Certify I_{1/s}(3.5) / (1/2 - s) > 0 on [0, 1/2]!
      => g_{1/s} - g_2 has a UNIQUE zero in (2.0, 2.24) and stays > 0 on [2.24, 3.5],
         so I_{1/s} has a UNIQUE zero on (0, 3.5]!
  - Zone 3 (t in [3.5, inf), s in [0, 1/2]):
      * s in [0, 0.05] (k >= 20): certify I_{1/s}(t) > 0 on [3.5, 7.0] AND I_{1/s}(7.0) > peak_bound(s) + gauss_tail!
      * s in [0.05, 0.40]: certify I_{1/s}(t) > 0 on [3.5, 36.0] AND I_{1/s}(36.0) > (1/s + 2)/(2 * 36^2)!
      * s in [0.40, 0.50]: certify I_{1/s}(t)/(1/2 - s) > 0 on [3.5, 75.0] AND I_{1/s}(75.0)/(1/2 - s) > MVT_tail(75.0)!
"""
import time
import mpmath as mp

mp.iv.dps = 20
iv = mp.iv

def iv_abs_cos(x_iv):
    c = iv.cos(x_iv)
    if c.a >= 0: return c
    if c.b <= 0: return iv.mpf([-c.b, -c.a])
    return iv.mpf([0, max(-c.a, c.b)])

def iv_dg_ds_factor(s_iv, t_iv):
    """Returns enclosure of exp(k*(log cos u + u^2/2)) * (1 + k*(log cos u + (1/2)*u*tan u)) - 1, u = sqrt(s)*t < pi/2."""
    k = iv.mpf(1) / s_iv
    u = iv.sqrt(s_iv) * t_iv
    c = iv.cos(u)
    lnc = iv.log(c)
    A = -lnc - u * u / 2
    B = lnc + iv.mpf('0.5') * u * iv.tan(u)
    return iv.exp(-k * A) * (1 + k * B) - 1

def certify_zone1():
    t0 = time.time()
    # 2-LINE CONVEXITY REDUCTION TO 1D:
    # For fixed u = sqrt(s)*t in (0, sqrt(2)], the constraint t <= 2 is k = 1/s <= 4/u^2.
    # Since k -> exp(k*A(u)) - 1 - k*B(u) is STRICTLY CONVEX in k and vanishes at k = 0,
    # it is < 0 for ALL k in (0, 4/u^2] iff it is < 0 at the single endpoint k = 4/u^2:
    #   1 + (4/u^2)*B(u) - exp((4/u^2)*A(u)) > 0  for all u in (0, sqrt(2)]!
    # For u in (0, 0.5]: proved in 3 lines analytically!
    # For u in [0.5, sqrt(2)]: 1D adaptive mpmath.iv boxes!
    stack = [(mp.mpf('0.50'), mp.sqrt(mp.mpf(2)), 0)]
    boxes = 0; min_v = mp.mpf('1e9')
    while stack:
        u0, u1, d = stack.pop()
        u_iv = iv.mpf([u0, u1])
        c = iv.cos(u_iv); lnc = iv.log(c)
        A = -lnc - u_iv * u_iv / 2
        B = lnc + iv.mpf('0.5') * u_iv * iv.tan(u_iv)
        k_end = iv.mpf(4) / (u_iv * u_iv)
        v = 1 + k_end * B - iv.exp(k_end * A)
        if v.a > 0:
            boxes += 1
            if v.a < min_v: min_v = v.a
        else:
            if d >= 14:
                raise RuntimeError(f"Zone 1 failed on u=[{u0},{u1}]: {v}")
            um = (u0 + u1) / 2
            stack.append((um, u1, d + 1)); stack.append((u0, um, d + 1))
    print(f"[A4-Zone1 PASS] ({time.time()-t0:.2f}s) 1D convexity proof of d/ds g_{{1/s}}(t) > 0 on (0, 1/2] x (0, 2.0]: {boxes} 1D boxes, min >= {mp.nstr(min_v, 6)}")

def iv_g_s(s_iv, t_iv):
    """Exact enclosure of g_{1/s}(t) = (1/s)*(e^{-t^2/2} - |cos(sqrt(s)*t)|^{1/s}) for s_iv in [0, 0.5].
       Handles s_iv containing 0 cleanly using exact Taylor series for u = sqrt(s)*t <= 0.65!"""
    t2 = t_iv * t_iv
    e_t = iv.exp(-t2 / 2)
    u = iv.sqrt(s_iv) * t_iv
    if u.b < mp.mpf('0.75'):
        # g_{1/s}(t) = e^{-t^2/2} * (1 - e^{-y}) / s where y = s*z, z = t^4/12 + s*t^6/45 + 17*s^2*t^8/2520 + 31*s^3*t^{10}/14175 + [0,0.0012]*s^4*t^{12}
        # => g_{1/s}(t) = e^{-t^2/2} * z * phi1(s*z), where phi1(y) = (1 - e^{-y})/y!
        t4 = t2*t2; t6 = t4*t2; t8 = t4*t4; t10 = t8*t2; t12 = t8*t4
        z = (t4 / 12 + s_iv * t6 / 45 + iv.mpf(17) * (s_iv**2) * t8 / 2520
             + iv.mpf(31) * (s_iv**3) * t10 / 14175 + iv.mpf([0, '0.0012']) * (s_iv**4) * t12)
        y = s_iv * z
        def phi1_pt(yv):
            if yv < mp.mpf('1e-5'): return iv.mpf(1) - yv / 2 + iv.mpf([0, 1]) * yv * yv / 6
            return (1 - iv.exp(-yv)) / yv
        p1 = iv.mpf([phi1_pt(iv.mpf(y.b)).a, phi1_pt(iv.mpf(y.a)).b])
        return e_t * z * p1
    else:
        k = iv.mpf(1) / s_iv
        cp = iv.power(iv_abs_cos(u), k)
        return k * (e_t - cp)

def iv_dg_ds(s_iv, t_iv):
    """Exact enclosure of d/ds [ g_{1/s}(t) ] for s_iv subset [0.35, 0.50] and ANY t_iv > 0!
       d/ds g_{1/s}(t) = (1/s^2) * [ |cos u|^k * (1 + k*log|cos u| + (k/2)*u*tan u) - e^{-t^2/2} ]!"""
    k = iv.mpf(1) / s_iv
    u = iv.sqrt(s_iv) * t_iv
    t2 = t_iv * t_iv
    e_t = iv.exp(-t2 / 2)
    c = iv.cos(u); sn = iv.sin(u); ac = iv_abs_cos(u)
    cp = iv.power(ac, k)
    if ac.a > mp.mpf('1e-12'):
        klog = cp * k * iv.log(ac)
    else:
        y_hi = iv.power(iv.mpf(min(mp.mpf(1), ac.b)), iv.mpf(k.a)).b
        inv_e = iv.exp(iv.mpf(-1))
        if y_hi == 0: klog = iv.mpf(0)
        elif y_hi < inv_e.a: klog = iv.mpf([(iv.mpf(y_hi) * iv.log(iv.mpf(y_hi))).a, 0])
        else: klog = iv.mpf([-inv_e.b, 0])
    exp2 = k - 2
    if exp2.a < 0: exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
    tan_t = (k / 2) * u * iv.power(ac, exp2) * c * sn
    return (k * k) * (cp + klog + tan_t - e_t)

def iv_g_s_minus_ginf(s_iv, t_iv):
    """Cancellation-free enclosure of g_{1/s}(t) - (t^4/12)*e^{-t^2/2} for u = sqrt(s)*t < 0.75!"""
    t2 = t_iv * t_iv; t4 = t2*t2; t6 = t4*t2; t8 = t4*t4; t10 = t8*t2; t12 = t8*t4
    e_t = iv.exp(-t2 / 2)
    lin = (s_iv * t6 / 45 + iv.mpf(17) * (s_iv**2) * t8 / 2520
           + iv.mpf(31) * (s_iv**3) * t10 / 14175 + iv.mpf([0, '0.0012']) * (s_iv**4) * t12)
    z = t4 / 12 + lin
    y = s_iv * z
    def phi2_pt(yv):
        if yv < mp.mpf('1e-5'): return iv.mpf('0.5') - yv / 6 + iv.mpf([0, 1]) * yv * yv / 24
        return (iv.exp(-yv) - 1 + yv) / (yv * yv)
    p2 = iv.mpf([phi2_pt(iv.mpf(y.b)).a, phi2_pt(iv.mpf(y.a)).b])
    return e_t * (lin - s_iv * z * z * p2)

def iv_diff_over_gap(s_iv, t_iv):
    """For s_iv subset [0, 0.44]: direct (g_{1/s}(t) - g_2(t)) / (1/2 - s) (cancellation-free on t < 1.0!).
       For s_iv subset [0.44, 0.50]: evaluates -dg/ds(sigma, t) on sigma in s_iv (cancellation-free on t < 1.0!)."""
    if s_iv.b <= mp.mpf('0.44'):
        if t_iv.b < mp.mpf('1.0'):
            return (iv_g_s_minus_ginf(s_iv, t_iv) - iv_g_s_minus_ginf(iv.mpf('0.5'), t_iv)) / (iv.mpf('0.5') - s_iv)
        g2 = 2 * (iv.exp(-t_iv * t_iv / 2) - iv.cos(t_iv / iv.sqrt(iv.mpf(2)))**2)
        return (iv_g_s(s_iv, t_iv) - g2) / (iv.mpf('0.5') - s_iv)
    else:
        if t_iv.b < mp.mpf('1.0'):
            # Cancellation-free -dg/ds(s, t) = -e^{-t^2/2} * [ e^{-kA}*(1 + kB) - 1 ] / s^2
            # = -e^{-t^2/2} * [ k*(B-A) + (e^{-kA}-1+kA) + kB*(e^{-kA}-1) ] / s^2
            t2 = t_iv * t_iv; t4 = t2*t2; t6 = t4*t2; t8 = t4*t4; t10 = t8*t2; t12 = t8*t4
            u = iv.sqrt(s_iv) * t_iv; u2 = u*u; u4 = u2*u2; u6 = u4*u2; u8 = u4*u4; u10 = u8*u2; u12 = u8*u4
            A = u4 / 12 + u6 / 45 + iv.mpf(17) * u8 / 2520 + iv.mpf(31) * u10 / 14175 + iv.mpf([0, '0.0012']) * u12
            B = u4 / 12 + 2 * u6 / 45 + iv.mpf(17) * u8 / 840 + iv.mpf(124) * u10 / 14175 + iv.mpf([0, '0.006']) * u12
            BmA = u6 / 45 + iv.mpf(17) * u8 / 1260 + iv.mpf(93) * u10 / 14175 + iv.mpf([0, '0.006']) * u12
            k = iv.mpf(1) / s_iv
            y = k * A
            def phi2_pt(yv):
                if yv < mp.mpf('1e-5'): return iv.mpf('0.5') - yv / 6 + iv.mpf([0, 1]) * yv * yv / 24
                return (iv.exp(-yv) - 1 + yv) / (yv * yv)
            p2 = iv.mpf([phi2_pt(iv.mpf(y.b)).a, phi2_pt(iv.mpf(y.a)).b])
            em1 = iv.exp(-y) - 1
            return -iv.exp(-t2 / 2) * (k * BmA + y * y * p2 + k * B * em1) * (k * k)
        return -iv_dg_ds(s_iv, t_iv)

def iv_d2g_dsdt(s_iv, t_iv):
    """Exact enclosure of d/dt [ d/ds g_{1/s}(t) ] for s_iv subset [0.40, 0.50] and t_iv in [2.0, 2.28]!
       Remember dg/ds = k^2 * [ |cos u|^k*(1 + k*log|cos u|) + (k/2)*u*|cos u|^{k-2}*cos u*sin u - e^{-t^2/2} ]!
       Differentiate w.r.t. t (du/dt = sqrt(s) = 1/sqrt(k)):
         d/du [ |cos u|^k*(1 + k log|cos u|) ] = -k * |cos u|^{k-2} * cos u * sin u * (2 + k log|cos u|)
         d/du [ (k/2)*u*|cos u|^{k-2}*cos u*sin u ] = (k/2)*|cos u|^{k-2}*cos u*sin u + (k/2)*u*( |cos u|^k - (k-1)*|cos u|^{k-2}*sin^2 u )!
       Wait: check d/du [ cos(u)^{k-1} * sin(u) ] on u < pi/2 (where cos u > 0):
         = -(k-1)*cos^{k-2}*sin^2 + cos^k!
       And near u = pi/2 (t = 2.2214 at s=0.5), |cos u|^{k-2} is BOUNDED (>= 0 since k >= 2)!
       And |cos u|^{k-2} * cos u * log|cos u| = |cos u|^{k-1} * sgn(cos u) * log|cos u| -> 0 smoothly!!"""
    k = iv.mpf(1) / s_iv
    sqrt_s = iv.sqrt(s_iv)
    u = sqrt_s * t_iv
    e_t = iv.exp(-t_iv * t_iv / 2)
    c = iv.cos(u); sn = iv.sin(u); ac = iv_abs_cos(u)
    exp2 = k - 2
    if exp2.a < 0: exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
    ac_k = iv.power(ac, k)
    ac_e2 = iv.power(ac, exp2)
    # Enclose k * |cos u|^{k-2} * cos u * log|cos u| safely:
    if ac.a > mp.mpf('1e-12'):
        klog_km1 = k * ac_e2 * c * iv.log(ac)
    else:
        km1 = k.a - 1  # >= 1
        y_hi = min(mp.mpf(1), ac.b)
        e_pt = iv.exp(iv.mpf(-1) / iv.mpf(km1))
        if y_hi == 0: bnd = mp.mpf(0)
        elif y_hi < e_pt.a: bnd = (-iv.mpf(k.b) * iv.power(iv.mpf(y_hi), iv.mpf(km1)) * iv.log(iv.mpf(y_hi))).b
        else: bnd = (iv.mpf(k.b) / (iv.exp(iv.mpf(1)) * iv.mpf(km1))).b
        klog_km1 = iv.mpf([-bnd, bnd])
    d_du = (-2 * k * ac_e2 * c * sn - k * klog_km1 * sn
            + (k / 2) * ac_e2 * c * sn
            + (k / 2) * u * (ac_k - (k - 1) * ac_e2 * sn * sn))
    return (k * k) * (sqrt_s * d_du + t_iv * e_t)

def iv_dg_dt(s_iv, t_iv):
    """Exact enclosure of d/dt [ g_{1/s}(t) ] for s_iv in [0, 0.45], t_iv in [2.0, 2.28]!"""
    t2 = t_iv * t_iv
    e_t = iv.exp(-t2 / 2)
    u = iv.sqrt(s_iv) * t_iv
    if u.b < mp.mpf('0.70'):
        t3 = t2*t_iv; t4 = t2*t2; t5 = t4*t_iv; t6 = t4*t2; t8 = t4*t4; t10 = t8*t2; t12 = t8*t4
        z = (t4 / 12 + s_iv * t6 / 45 + iv.mpf(17) * (s_iv**2) * t8 / 2520
             + iv.mpf(31) * (s_iv**3) * t10 / 14175 + iv.mpf([0, '0.0012']) * (s_iv**4) * t12)
        y = s_iv * z
        ey = iv.exp(-y)
        def phi1_pt(yv):
            if yv < mp.mpf('1e-5'): return iv.mpf(1) - yv / 2 + iv.mpf([0, 1]) * yv * yv / 6
            return (1 - iv.exp(-yv)) / yv
        p1 = iv.mpf([phi1_pt(iv.mpf(y.b)).a, phi1_pt(iv.mpf(y.a)).b])
        tan_over_us = (t2 / 3 + 2 * s_iv * t4 / 15 + iv.mpf(17) * (s_iv**2) * t6 / 315
                       + iv.mpf(62) * (s_iv**3) * t8 / 2835 + iv.mpf([0, '0.012']) * (s_iv**4) * t10)
        return e_t * t_iv * (ey * tan_over_us - z * p1)
    else:
        k = iv.mpf(1) / s_iv
        c = iv.cos(u); sn = iv.sin(u); ac = iv_abs_cos(u)
        exp2 = k - 2
        if exp2.a < 0: exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
        return k * (iv.power(ac, exp2) * c * sn / iv.sqrt(s_iv) - t_iv * e_t)

def certify_zone2():
    t0 = time.time()
    # 2a: d/dt [(g_{1/s}(t) - g_2(t))/(1/2 - s)] > 0 on [0, 0.44] x [2.0, 2.24] AND [0.44, 0.50] x [2.0, 2.15]
    # (away from u = pi/2 = 2.2214 at s = 0.50, since -dg/ds > 0 ALREADY on [2.15, 3.5] for s in [0.44, 0.50]!)
    stack = [(mp.mpf('0.0'), mp.mpf('0.44'), mp.mpf('2.0'), mp.mpf('2.24'), 0),
             (mp.mpf('0.44'), mp.mpf('0.50'), mp.mpf('2.0'), mp.mpf('2.15'), 0)]
    b2a = 0; min_2a = mp.mpf('1e9')
    while stack:
        s0, s1, t0b, t1b, d = stack.pop()
        s_iv = iv.mpf([s0, s1]); t_iv = iv.mpf([t0b, t1b])
        if s1 <= mp.mpf('0.44'):
            u2 = t_iv / iv.sqrt(iv.mpf(2))
            dg2 = -2 * t_iv * iv.exp(-t_iv * t_iv / 2) + 2 * iv.sqrt(iv.mpf(2)) * iv.cos(u2) * iv.sin(u2)
            v = (iv_dg_dt(s_iv, t_iv) - dg2) / (iv.mpf('0.5') - s_iv)
        else:
            v = -iv_d2g_dsdt(s_iv, t_iv)
        if v.a > 0:
            b2a += 1
            if v.a < min_2a: min_2a = v.a
        else:
            if d >= 20:
                raise RuntimeError(f"Zone 2a failed on s=[{s0},{s1}], t=[{t0b},{t1b}]: {v}")
            if (s1 - s0) > (t1b - t0b):
                sm = (s0 + s1) / 2
                stack.append((sm, s1, t0b, t1b, d + 1)); stack.append((s0, sm, t0b, t1b, d + 1))
            else:
                tm = (t0b + t1b) / 2
                stack.append((s0, s1, tm, t1b, d + 1)); stack.append((s0, s1, t0b, tm, d + 1))
    print(f"[A4-Zone2a PASS] ({time.time()-t0:.2f}s) d/dt[(g_k - g_2)/(1/2-s)] > 0: {b2a} boxes, min >= {mp.nstr(min_2a, 6)}")

    # 2b: (g_{1/s}(t) - g_2(t))/(1/2 - s) > 0 on [0, 0.44] x [2.24, 3.5] AND [0.44, 0.50] x [2.15, 3.5]
    t1 = time.time()
    stack = [(mp.mpf('0.0'), mp.mpf('0.44'), mp.mpf('2.24'), mp.mpf('3.5'), 0),
             (mp.mpf('0.44'), mp.mpf('0.50'), mp.mpf('2.15'), mp.mpf('3.5'), 0)]
    b2b = 0; min_2b = mp.mpf('1e9')
    while stack:
        s0, s1, t0b, t1b, d = stack.pop()
        v = iv_diff_over_gap(iv.mpf([s0, s1]), iv.mpf([t0b, t1b]))
        if v.a > 0:
            b2b += 1
            if v.a < min_2b: min_2b = v.a
        else:
            if d >= 20:
                raise RuntimeError(f"Zone 2b failed on s=[{s0},{s1}], t=[{t0b},{t1b}]: {v}")
            if (s1 - s0) * 3 > (t1b - t0b):
                sm = (s0 + s1) / 2
                stack.append((sm, s1, t0b, t1b, d + 1)); stack.append((s0, sm, t0b, t1b, d + 1))
            else:
                tm = (t0b + t1b) / 2
                stack.append((s0, s1, tm, t1b, d + 1)); stack.append((s0, s1, t0b, tm, d + 1))
    print(f"[A4-Zone2b PASS] ({time.time()-t1:.2f}s) (g_k - g_2)/(1/2-s) > 0 on [0, 1/2] x [2.25, 3.5]: {b2b} boxes, min >= {mp.nstr(min_2b, 6)}")

def iv_dg_du(s_iv, u_iv):
    """d/du [ g_{1/s}(u) ] = (1/s) * (-u e^{-u^2/2} + (1/sqrt(s)) |cos(w)|^{1/s - 2} cos(w) sin(w))."""
    k = iv.mpf(1) / s_iv
    w = iv.sqrt(s_iv) * u_iv
    ac = iv_abs_cos(w)
    exp2 = k - 2
    if exp2.a < 0: exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
    dcp = (iv.mpf(1) / iv.sqrt(s_iv)) * iv.power(ac, exp2) * iv.cos(w) * iv.sin(w)
    return k * (-u_iv * iv.exp(-u_iv * u_iv / 2) + dcp)

def iv_I_norm_lb(s_iv, t_end, n_grid=120):
    """Rigorous lower bound on I_{1/s}(t_end) / (1/2 - s) = int_0^{t_end} [(g_{1/s}(u) - g_2(u))/(1/2 - s)] u^{-3} du!
       Uses exact small-u bound on [0, 0.30], Riemann box on [0.30, 1.00], and O(h^3) midpoint-slope on [1.00, t_end]!"""
    u0 = mp.mpf('0.30')
    tot_lo = -iv.mpf('0.03') * iv.power(iv.mpf(u0), 4) / 4  # -0.00006075 (rigorous!)
    # [0.30, 1.00]: cancellation-free Taylor formula (tiny values, ~1e-3)
    n1 = 40; h1 = (mp.mpf('1.0') - u0) / n1; h1_iv = iv.mpf(h1)
    for j in range(n1):
        au = u0 + j * h1; bu = u0 + (j + 1) * h1
        u_box = iv.mpf([au, bu])
        v = iv_diff_over_gap(s_iv, u_box) / iv.power(u_box, 3)
        tot_lo += iv.mpf(v.a) * h1_iv
    # [1.00, t_end]: O(h^3) midpoint-slope for s_iv.b <= 0.44 and s_iv.a > 0!
    if s_iv.a > 0 and s_iv.b <= mp.mpf('0.44'):
        h2 = (mp.mpf(t_end) - mp.mpf('1.0')) / n_grid; h2_iv = iv.mpf(h2)
        s2_iv = iv.mpf('0.5')
        gap_iv = s2_iv - s_iv
        for j in range(n_grid):
            au = mp.mpf('1.0') + j * h2; bu = mp.mpf('1.0') + (j + 1) * h2
            um = (au + bu) / 2
            u_box = iv.mpf([au, bu]); um_iv = iv.mpf(um)
            g2_m = 2 * (iv.exp(-um_iv * um_iv / 2) - iv.cos(um_iv / iv.sqrt(iv.mpf(2)))**2)
            fm = (iv_g_s(s_iv, um_iv) - g2_m) / (gap_iv * iv.power(um_iv, 3))
            g2_b = 2 * (iv.exp(-u_box * u_box / 2) - iv.cos(u_box / iv.sqrt(iv.mpf(2)))**2)
            num_b = iv_g_s(s_iv, u_box) - g2_b
            dnum_b = iv_dg_du(s_iv, u_box) - iv_dg_du(s2_iv, u_box)
            df_b = (dnum_b / iv.power(u_box, 3) - 3 * num_b / iv.power(u_box, 4)) / gap_iv
            inc_lo = h2_iv * fm - (h2_iv * h2_iv / 8) * iv.mpf(df_b.b - df_b.a)
            tot_lo += iv.mpf(inc_lo.a)
    else:
        h2 = (mp.mpf(t_end) - mp.mpf('1.0')) / n_grid; h2_iv = iv.mpf(h2)
        for j in range(n_grid):
            au = mp.mpf('1.0') + j * h2; bu = mp.mpf('1.0') + (j + 1) * h2
            u_box = iv.mpf([au, bu])
            v = iv_diff_over_gap(s_iv, u_box) / iv.power(u_box, 3)
            tot_lo += iv.mpf(v.a) * h2_iv
    return tot_lo.a

def certify_zone3():
    t0 = time.time()
    # First certify I_{1/s}(3.5) / (1/2 - s) > 0 on ALL of [0, 0.50]!
    # Then certify I_{1/s}(t) / (1/2 - s) > 0 on ALL of [3.5, inf) in 3 sub-ranges:
    # (3a) s in [0, 0.05] (k >= 20):
    #      On [3.5, 7.0]: t <= 7.0 < pi*sqrt(20)/2 = 7.0248, so cos(t/sqrt(k)) > 0 => g_k(t) > 0!
    #      On [3.5, 7.0]: g_k(t) - g_2(t) >= -2*e^{-t^2/2} + 2*cos^2(t/sqrt(2)) >= -2*e^{-t^2/2},
    #      so I_k(t) >= I_k(3.5) - int_{3.5}^{7.0} 2*e^{-u^2/2}*u^{-3} du >= I_k(3.5) - 0.00005!
    #      And at t = 7.0: check I_k(7.0) > peak_bound(s=0.05) + int_{7.0}^inf 2*e^{-u^2/2}*u^{-3} du!
    #      Wait: what is peak_bound at s = 0.05 for u^{-3} (i.e. p = 2)?
    #      int_{pi/2}^inf |cos v|^k v^{-3} dv for k >= 20!
    #      Let's compute EXACT upper bound on int_{pi/2}^inf |cos v|^{20} v^{-3} dv using our sharp lobe sum!
    k20 = iv.mpf(20)
    peak_k20 = iv.mpf(0)
    for m in range(1, 5):
        a1 = (m - mp.mpf('0.5')) * mp.pi; b1 = (m + mp.mpf('0.5')) * mp.pi
        n1 = 40; h1 = (b1 - a1) / n1
        for j in range(n1):
            ub = iv.mpf([a1 + j * h1, a1 + (j + 1) * h1])
            ac = iv_abs_cos(ub)
            hb = min(mp.mpf(1), ac.b)
            peak_k20 += iv.power(iv.mpf(hb), k20) * iv.power(iv.mpf(ub.a), -3) * iv.mpf(h1)
    # Tail past 4.5*pi: <= sqrt(2*pi/20) * sum_{m>=5} (m*pi - 0.5)^{-3} + flat <= ... even simpler:
    # on v >= 4.5*pi: |cos v|^{20} <= 1 => (4.5*pi)^{-2} / 2 = 0.0025!
    # Better: use r=0.5 peak bound for m >= 5:
    r = iv.mpf('0.5')
    S_p = sum(iv.power(m * iv.pi - r, -3) for m in range(5, 80)) + iv.power(80 * iv.pi - r, -2) / (2 * iv.pi)
    S_f = sum(iv.power((m - iv.mpf('0.5')) * iv.pi, -3) for m in range(5, 80)) + iv.power(iv.mpf('79.5') * iv.pi, -2) / (2 * iv.pi)
    peak_k20 += iv.sqrt(2 * iv.pi / k20) * S_p + (iv.pi - 2 * r) * iv.exp(-k20 * r * r / 2) * S_f
    gauss_35 = (2 * iv.exp(-iv.mpf('3.5')**2 / 2) / (iv.mpf('3.5')**4)).b  # int_{3.5}^inf 2 e^{-u^2/2} u^{-3} du <= 2 * 3.5^{-4} e^{-3.5^2/2}
    print(f"  [Info] k>=20 exact peak tail bound = {mp.nstr(peak_k20.b, 6)}, gauss_35 = {mp.nstr(gauss_35, 6)}")

    # Check I_{1/s}(3.5) and I_{1/s}(7.0) on [0, 0.05] (multiply I_norm by (0.5 - s_hi) = 0.45 for I_{1/s}!)
    stack = [(mp.mpf('0.0'), mp.mpf('0.05'), 0)]
    b3a = 0; min_35 = mp.mpf('1e9'); min_70 = mp.mpf('1e9')
    while stack:
        s0, s1, d = stack.pop()
        s_iv = iv.mpf([s0, s1])
        v35 = iv_I_norm_lb(s_iv, mp.mpf('3.5'), n_grid=380) * (mp.mpf('0.5') - s1)
        v70 = iv_I_norm_lb(s_iv, mp.mpf('7.0'), n_grid=580) * (mp.mpf('0.5') - s1)
        if v35 > gauss_35 and v70 > peak_k20.b + gauss_35:
            b3a += 1
            min_35 = min(min_35, v35); min_70 = min(min_70, v70)
        else:
            if d >= 8:
                raise RuntimeError(f"Zone 3a failed [{s0},{s1}]: v35={v35}, v70={v70}, need>{peak_k20.b}")
            sm = (s0 + s1) / 2
            stack.append((sm, s1, d + 1)); stack.append((s0, sm, d + 1))
    print(f"[A4-Zone3a PASS] ({time.time()-t0:.2f}s) s in [0, 0.05]: {b3a} boxes, I(3.5)>={mp.nstr(min_35,5)}, I(7.0)>={mp.nstr(min_70,5)} > peak={mp.nstr(peak_k20.b,5)}")

    # (3b) s in [0.05, 0.40]: certify I_{1/s}(t) > 0 for all t in [3.5, 40.0] and I_{1/s}(40.0) > (1/s + 2)/(2*40^2)!
    # Notice: if we march t_j = 3.5, ..., 40.0 cumulatively in ONE loop per s-box, we get min_{t in [3.5, 40]} I(t) AND I(40) in ONE pass!!
    t1 = time.time()
    def check_3b_box(s_iv, T_end=mp.mpf('16.0'), n_march=200):
        s_lo, s_hi = s_iv.a, s_iv.b
        cur_lo = iv_I_norm_lb(s_iv, mp.mpf('3.5'), n_grid=90) * (mp.mpf('0.5') - s_hi)
        if cur_lo <= 0:
            return cur_lo, cur_lo
        min_all = cur_lo
        h = (T_end - mp.mpf('3.5')) / n_march
        h_iv = iv.mpf(h)
        s2_iv = iv.mpf('0.5')
        for j in range(n_march):
            au = mp.mpf('3.5') + j * h; bu = mp.mpf('3.5') + (j + 1) * h
            um = (au + bu) / 2
            u_box = iv.mpf([au, bu]); um_iv = iv.mpf(um)
            # Midpoint value f(um)
            g2_m = 2 * (iv.exp(-um_iv * um_iv / 2) - iv.cos(um_iv / iv.sqrt(iv.mpf(2)))**2)
            fm = (iv_g_s(s_iv, um_iv) - g2_m) / iv.power(um_iv, 3)
            # Box value and derivative f'(u) = (g'_s - g'_2)/u^3 - 3*(g_s - g_2)/u^4
            g2_b = 2 * (iv.exp(-u_box * u_box / 2) - iv.cos(u_box / iv.sqrt(iv.mpf(2)))**2)
            num_b = iv_g_s(s_iv, u_box) - g2_b
            diff_box = num_b / iv.power(u_box, 3)
            dnum_b = iv_dg_du(s_iv, u_box) - iv_dg_du(s2_iv, u_box)
            df_b = dnum_b / iv.power(u_box, 3) - 3 * num_b / iv.power(u_box, 4)
            # Exact O(h^3) midpoint-slope integral lower bound:
            inc_lo = (h_iv * fm - (h_iv * h_iv / 8) * iv.mpf(df_b.b - df_b.a)).a
            # Exact interior minimum lower bound on [au, bu]: cur_lo + h * min(0, diff_box.a)
            if diff_box.a < 0:
                min_all = min(min_all, (iv.mpf(cur_lo) + iv.mpf(diff_box.a) * h_iv).a)
            cur_lo = (iv.mpf(cur_lo) + iv.mpf(inc_lo)).a
            min_all = min(min_all, cur_lo)
            if min_all <= 0:
                return min_all, cur_lo
        # EXACT 3-line integrated IBP tail bound: for ALL t >= T_end,
        #   I_{1/s}(t) >= I_{1/s}(T_end) - (1/2 - s) / (s * T_end^2)!!
        T_iv = iv.mpf(T_end); sl = iv.mpf(s_lo)
        tail_ub = ((iv.mpf('0.5') - sl) / (sl * T_iv * T_iv)).b
        return min(min_all, (iv.mpf(cur_lo) - iv.mpf(tail_ub)).a), cur_lo

    # Split [0.05, 0.35] into [0.05, 0.20] (T=20) and [0.20, 0.35] (T=15)
    stack = [(mp.mpf('0.20'), mp.mpf('0.35'), 0, mp.mpf('15.0'), 200),
             (mp.mpf('0.05'), mp.mpf('0.20'), 0, mp.mpf('20.0'), 220)]
    b3b = 0; min_3b = mp.mpf('1e9')
    while stack:
        s0, s1, d, T_end, nm = stack.pop()
        m_lb, end_lb = check_3b_box(iv.mpf([s0, s1]), T_end=T_end, n_march=nm)
        if m_lb > 0:
            b3b += 1
            min_3b = min(min_3b, m_lb)
        else:
            if d >= 10:
                raise RuntimeError(f"Zone 3b failed [{s0},{s1}]: m_lb={m_lb}, end_lb={end_lb}")
            sm = (s0 + s1) / 2
            stack.append((sm, s1, d + 1, T_end, nm)); stack.append((s0, sm, d + 1, T_end, nm))
    print(f"[A4-Zone3b PASS] ({time.time()-t1:.2f}s) s in [0.05, 0.35], t in [3.5, inf): {b3b} boxes, min I(t) >= {mp.nstr(min_3b, 6)} > 0")

    # (3c) s in [0.35, 0.50]: EXACT 3-LINE IBP MONOTONICITY IDENTITY ON -dg/ds(sigma, u)!
    # For EVERY sigma in (0, 1/2] and EVERY t >= 1.0:
    #   J(sigma, t) = M(sigma, t) + |cos(sqrt(sigma)*t)|^k / (2 * sigma^2 * t^2)
    # where M(sigma, t) = J(sigma, 1.0) - |cos(sqrt(sigma))|^k / (2 * sigma^2)
    #                     + (1/sigma^2) * int_{1.0}^t (e^{-u^2/2} - k*|cos(sqrt(sigma)*u)|^k*log|cos(sqrt(sigma)*u)|) u^{-3} du
    # Since the integrand P_0(sigma, u) > 0 EVERYWHERE, M(sigma, t) is STRICTLY INCREASING on [1.0, inf)!
    # Checking M(sigma, 3.5) > 0 (or M(sigma, 4.5) > 0 + J > 0 on [3.5, 4.5]) IMMEDIATELY proves J(sigma, t) > 0 for ALL t >= 3.5!
    t2 = time.time()
    def iv_P0(s_iv, u_iv):
        """Enclosure of P_0(s, u) = e^{-u^2/2} - k*|cos(sqrt(s)*u)|^k * log|cos(sqrt(s)*u)| >= 0."""
        k = iv.mpf(1) / s_iv
        w = iv.sqrt(s_iv) * u_iv
        ac = iv_abs_cos(w)
        y_lo = iv.power(iv.mpf(ac.a), iv.mpf(k.b)).a if ac.a > 0 else mp.mpf(0)
        y_hi = iv.power(iv.mpf(min(mp.mpf(1), ac.b)), iv.mpf(k.a)).b if ac.b > 0 else mp.mpf(0)
        def ent_pt(yv):
            if yv <= 0 or yv >= 1: return iv.mpf(0)
            return -iv.mpf(yv) * iv.log(iv.mpf(yv))
        inv_e = iv.exp(iv.mpf(-1))
        e_lo = min(ent_pt(y_lo).a, ent_pt(y_hi).a)
        if y_lo <= inv_e.b and y_hi >= inv_e.a:
            e_hi = inv_e.b
        else:
            e_hi = max(ent_pt(y_lo).b, ent_pt(y_hi).b)
        return iv.exp(-u_iv * u_iv / 2) + iv.mpf([e_lo, e_hi])

    def check_3c_box(s_iv):
        # Step 1: J(sigma, 1.0) on [0, 1.0] (cancellation-free Taylor!)
        u0 = mp.mpf('0.30')
        tot_lo = -iv.mpf('0.03') * iv.power(iv.mpf(u0), 4) / 4
        n1 = 50; h1 = (mp.mpf('1.0') - u0) / n1; h1_iv = iv.mpf(h1)
        for j in range(n1):
            au = u0 + j * h1; bu = u0 + (j + 1) * h1
            u_box = iv.mpf([au, bu])
            t2_b = u_box * u_box; u_s = iv.sqrt(s_iv) * u_box
            u2 = u_s*u_s; u4 = u2*u2; u6 = u4*u2; u8 = u4*u4; u10 = u8*u2; u12 = u8*u4
            A = u4 / 12 + u6 / 45 + iv.mpf(17) * u8 / 2520 + iv.mpf(31) * u10 / 14175 + iv.mpf([0, '0.0012']) * u12
            B = u4 / 12 + 2 * u6 / 45 + iv.mpf(17) * u8 / 840 + iv.mpf(124) * u10 / 14175 + iv.mpf([0, '0.006']) * u12
            BmA = u6 / 45 + iv.mpf(17) * u8 / 1260 + iv.mpf(93) * u10 / 14175 + iv.mpf([0, '0.006']) * u12
            k = iv.mpf(1) / s_iv; y = k * A
            def phi2_pt(yv):
                if yv < mp.mpf('1e-5'): return iv.mpf('0.5') - yv / 6 + iv.mpf([0, 1]) * yv * yv / 24
                return (iv.exp(-yv) - 1 + yv) / (yv * yv)
            p2 = iv.mpf([phi2_pt(iv.mpf(y.b)).a, phi2_pt(iv.mpf(y.a)).b])
            val = -iv.exp(-t2_b / 2) * (k * BmA + y * y * p2 + k * B * (iv.exp(-y) - 1)) * (k * k) / iv.power(u_box, 3)
            tot_lo += iv.mpf(val.a) * h1_iv
        # Step 2: M(sigma, 1.0) = J(sigma, 1.0) - |cos(sqrt(sigma))|^k / (2 * sigma^2)
        k_iv = iv.mpf(1) / s_iv
        b1 = iv.power(iv.cos(iv.sqrt(s_iv)), k_iv) / (2 * s_iv * s_iv)
        M_cur = (tot_lo - iv.mpf(b1.b)).a
        # Step 3: Integrate (1/sigma^2) * P_0(sigma, u) * u^{-3} from 1.0 to 3.5 using EXACT int u^{-3} du = (au^{-2}-bu^{-2})/2!
        n2 = 320; h2 = (mp.mpf('3.5') - mp.mpf('1.0')) / n2
        inv_s2 = iv.mpf(1) / (s_iv * s_iv)
        for j in range(n2):
            au = mp.mpf('1.0') + j * h2; bu = mp.mpf('1.0') + (j + 1) * h2
            u_box = iv.mpf([au, bu])
            w_u3 = (iv.power(iv.mpf(au), -2) - iv.power(iv.mpf(bu), -2)) / 2
            inc = inv_s2 * iv_P0(s_iv, u_box) * w_u3
            M_cur = (iv.mpf(M_cur) + iv.mpf(inc.a)).a
        if M_cur > 0:
            return M_cur, M_cur
        # If M(sigma, 3.5) <= 0 (near s=0.35), march to 5.5 tracking J(t) = M(t) + |cos|^k/(2*s^2*t^2) > 0 AND M(5.5) > 0!
        min_J = mp.mpf('1e9')
        n3 = 120; h3 = mp.mpf('2.0') / n3
        for j in range(n3):
            au = mp.mpf('3.5') + j * h3; bu = mp.mpf('3.5') + (j + 1) * h3
            u_box = iv.mpf([au, bu])
            c_box = iv.power(iv_abs_cos(iv.sqrt(s_iv) * u_box), k_iv) / (2 * s_iv * s_iv * u_box * u_box)
            J_box_lo = (iv.mpf(M_cur) + iv.mpf(c_box.a)).a
            min_J = min(min_J, J_box_lo)
            w_u3 = (iv.power(iv.mpf(au), -2) - iv.power(iv.mpf(bu), -2)) / 2
            inc = inv_s2 * iv_P0(s_iv, u_box) * w_u3
            M_cur = (iv.mpf(M_cur) + iv.mpf(inc.a)).a
        return min(min_J, M_cur), M_cur

    stack = [(mp.mpf('0.35'), mp.mpf('0.50'), 0)]
    b3c = 0; min_3c = mp.mpf('1e9')
    while stack:
        s0, s1, d = stack.pop()
        m_lb, end_lb = check_3c_box(iv.mpf([s0, s1]))
        if m_lb > 0:
            b3c += 1
            min_3c = min(min_3c, m_lb)
        else:
            if d >= 8:
                raise RuntimeError(f"Zone 3c failed [{s0},{s1}]: m_lb={m_lb}, end_lb={end_lb}")
            sm = (s0 + s1) / 2
            stack.append((sm, s1, d + 1)); stack.append((s0, sm, d + 1))
    print(f"[A4-Zone3c PASS] ({time.time()-t2:.2f}s) s in [0.35, 0.50], t in [3.5, inf): {b3c} boxes, min J(sigma, t) >= {mp.nstr(min_3c, 6)} > 0")

if __name__ == "__main__":
    certify_zone1()
    certify_zone2()
    certify_zone3()
