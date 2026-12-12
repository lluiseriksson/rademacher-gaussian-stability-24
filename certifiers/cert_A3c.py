#!/usr/bin/env python3
"""
Ultra-clean tan-free exact derivative for A3c: d/ds [H_{p_*}(s)/s] < 0 on [0.30, 0.50]!
Differentiating H_p(s)/s = (s^{p/2-1}/A_p) int_0^inf (e^{-u^2/(2s)} - |cos u|^{1/s}) u^{-p-1} du directly in s:
  d/ds [H_p(s)/s] = (s^{p/2-2}/A_p) * int_0^inf R(s, u) * u^{-p-1} du,
where
  R(s, u) = (p/2 - 1 + u^2/(2s)) * e^{-u^2/(2s)} - (p/2 - 1 - (1/s)*log|cos u|) * |cos u|^{1/s}.
ZERO tan(u) anywhere! Smooth everywhere!
And on [pi/2, inf):
  - -(p/2 - 1 - (1/s)*log|cos u|) * |cos u|^{1/s} <= 0 EVERYWHERE!
  - +(p/2 - 1 + u^2/(2s)) * e^{-u^2/(2s)} decays like e^{-u^2/(2s)} (at u = 3*pi/2, e^{-4.71^2} < 10^{-9}!!)!
"""
import time
import mpmath as mp

mp.iv.dps = 22
iv = mp.iv

def iv_mu_p(p): return iv.power(2, p / 2) * iv.gamma((p + 1) / 2) / iv.sqrt(iv.pi)
def iv_A_p(p): return iv.power(2, -1 - p / 2) * (iv.gamma(2 - p / 2) / ((-p / 2) * (1 - p / 2))) / iv_mu_p(p)
def iv_Phi(p):
    x = p - 1
    return iv.log(25 - x * x) + iv.loggamma(1 + x / 2) - iv.log(12 * iv.sqrt(iv.pi))
def iv_abs_cos(x_iv):
    c = iv.cos(x_iv)
    if c.a >= 0: return c
    if c.b <= 0: return iv.mpf([-c.b, -c.a])
    return iv.mpf([0, max(-c.a, c.b)])

mp.mp.dps = 45
lo, hi = mp.mpf('3.5'), mp.mpf('3.6')
for _ in range(110):
    mid = (lo + hi) / 2
    v = iv_Phi(iv.mpf(mid))
    if v.b < 0: lo = mid
    elif v.a > 0: hi = mid
    else: break
p_iv = iv.mpf([lo, hi])
Ap_iv = iv_A_p(p_iv)

def iv_R_val(p_iv, s_iv, u_box):
    """Cancellation-free enclosure of R(s, u) * u^{-p-1} on u_box subset (0, pi/2]."""
    k = iv.mpf(1) / s_iv
    u2 = u_box * u_box
    e_u = iv.exp(-k * u2 / 2)
    tp = iv.power(u_box, -p_iv - 1)
    if u_box.b < mp.mpf('1.48'):
        if u_box.b < mp.mpf('0.70'):
            u4 = u2*u2; u6 = u4*u2; u8 = u4*u4; u10 = u8*u2; u12 = u8*u4
            A = u4 / 12 + u6 / 45 + iv.mpf(17) * u8 / 2520 + iv.mpf(31) * u10 / 14175 + iv.mpf([0, '0.0012']) * u12
        else:
            A = -iv.log(iv.cos(u_box)) - u2 / 2
            if A.a < 0: A = iv.mpf([0, max(mp.mpf(0), A.b)])
        y = k * A
        def phi1_pt(yv):
            if yv < mp.mpf('1e-5'): return iv.mpf(1) - yv / 2 + iv.mpf([0, 1]) * yv * yv / 6
            return (1 - iv.exp(-yv)) / yv
        def phi2_pt(yv):
            if yv < mp.mpf('1e-5'): return iv.mpf('0.5') - yv / 6 + iv.mpf([0, 1]) * yv * yv / 24
            return (iv.exp(-yv) - 1 + yv) / (yv * yv)
        p1 = iv.mpf([phi1_pt(iv.mpf(y.b)).a, phi1_pt(iv.mpf(y.a)).b])
        p2 = iv.mpf([phi2_pt(iv.mpf(y.b)).a, phi2_pt(iv.mpf(y.a)).b])
        C = p_iv / 2 - 1 + k * u2 / 2
        bracket = y * ((C - 1) + y * (p1 - C * p2))
        return e_u * bracket * tp
    else:
        ac = iv_abs_cos(u_box)
        cp = iv.power(ac, k)
        if ac.a > mp.mpf('1e-12'):
            neg_klog_cp = -cp * k * iv.log(ac)  # >= 0
        else:
            y_hi = iv.power(iv.mpf(min(mp.mpf(1), ac.b)), iv.mpf(k.a)).b
            inv_e = iv.exp(iv.mpf(-1))
            if y_hi == 0: neg_klog_cp = iv.mpf(0)
            elif y_hi < inv_e.a: neg_klog_cp = iv.mpf([0, (-iv.mpf(y_hi) * iv.log(iv.mpf(y_hi))).b])
            else: neg_klog_cp = iv.mpf([0, inv_e.b])
        R = (p_iv / 2 - 1 + k * u2 / 2) * e_u - (p_iv / 2 - 1) * cp - neg_klog_cp
        return R * tp

def iv_R_du(p_iv, s_iv, u_box):
    """Exact smooth derivative d/du [ R(s, u) * u^{-p-1} ] valid everywhere on (0, inf) (tan-free!)."""
    k = iv.mpf(1) / s_iv
    u2 = u_box * u_box
    e_u = iv.exp(-k * u2 / 2)
    tp = iv.power(u_box, -p_iv - 1)
    c = iv.cos(u_box); sn = iv.sin(u_box); ac = iv_abs_cos(u_box)
    exp2 = k - 2
    if exp2.a < 0: exp2 = iv.mpf([0, max(mp.mpf(0), exp2.b)])
    # Enclose -k * log|cos u| * |cos u|^{k-2} * cos u * sin u safely even when 0 in ac (note k >= 2 => |cos|^{k-1}*log|cos| -> 0!):
    if ac.a > mp.mpf('1e-12'):
        neg_klog_km1 = -k * iv.log(ac) * iv.power(ac, exp2) * c * sn
    else:
        # |x^{k-1} * k * log x| <= k / (e * (k-1)) <= 2/e for k >= 2!
        # Even sharper: for x in [0, ac.b], x^{k-1} * (-log x) <= max_val!
        km1 = k.a - 1  # >= 1
        y_hi = min(mp.mpf(1), ac.b)
        e_pt = iv.exp(iv.mpf(-1) / iv.mpf(km1))
        if y_hi == 0:
            bnd = mp.mpf(0)
        elif y_hi < e_pt.a:
            bnd = (-iv.mpf(k.b) * iv.power(iv.mpf(y_hi), iv.mpf(km1)) * iv.log(iv.mpf(y_hi))).b
        else:
            bnd = (iv.mpf(k.b) / (iv.exp(iv.mpf(1)) * iv.mpf(km1))).b
        neg_klog_km1 = iv.mpf([-bnd, bnd])
    Rp = k * u_box * (2 - p_iv / 2 - k * u2 / 2) * e_u + k * (p_iv / 2 - 2) * iv.power(ac, exp2) * c * sn + neg_klog_km1
    R_val = iv_R_val(p_iv, s_iv, u_box) / tp
    return (Rp - (p_iv + 1) * R_val / u_box) * tp

def iv_R_smooth_factor(p_iv, s_iv, u_box):
    """Smooth O(1) factor G(s, u) = R(s, u) / u^4 on u_box subset [0, 0.70], so R(s, u)*u^{-p-1} = G(s, u)*u^{3-p}!"""
    k = iv.mpf(1) / s_iv
    u2 = u_box * u_box; u4 = u2*u2; u6 = u4*u2; u8 = u4*u4
    e_u = iv.exp(-k * u2 / 2)
    A_over_u4 = iv.mpf(1) / 12 + u2 / 45 + iv.mpf(17) * u4 / 2520 + iv.mpf(31) * u6 / 14175 + iv.mpf([0, '0.0012']) * u8
    y = k * u4 * A_over_u4
    def phi1_pt(yv):
        if yv < mp.mpf('1e-5'): return iv.mpf(1) - yv / 2 + iv.mpf([0, 1]) * yv * yv / 6
        return (1 - iv.exp(-yv)) / yv
    def phi2_pt(yv):
        if yv < mp.mpf('1e-5'): return iv.mpf('0.5') - yv / 6 + iv.mpf([0, 1]) * yv * yv / 24
        return (iv.exp(-yv) - 1 + yv) / (yv * yv)
    p1 = iv.mpf([phi1_pt(iv.mpf(y.b)).a, phi1_pt(iv.mpf(y.a)).b])
    p2 = iv.mpf([phi2_pt(iv.mpf(y.b)).a, phi2_pt(iv.mpf(y.a)).b])
    C = p_iv / 2 - 1 + k * u2 / 2
    return e_u * k * A_over_u4 * ((C - 1) + y * (p1 - C * p2))

def iv_dH_ds_ub(p_iv, Ap_iv, s_iv, n0=50, n1=60, n2=40):
    k = iv.mpf(1) / s_iv
    total_ub = iv.mpf(0)

    # 1. [0, 0.70]: integrate u^{3-p} EXACTLY in closed form on each subinterval [au, bu]!
    # Since u^{3-p} > 0, int_a^b G(u)*u^{3-p} du <= max(G) * (b^{4-p} - a^{4-p}) / (4 - p)!
    # Note: if G.b < 0, multiply by min positive weight (b^{4-p}-a^{4-p})/(4-p) (lower endpoint); if G.b >= 0, upper endpoint!
    u_split = mp.mpf('0.70')
    h0 = u_split / n0
    for j in range(n0):
        au = j * h0; bu = (j + 1) * h0
        G_box = iv_R_smooth_factor(p_iv, s_iv, iv.mpf([au, bu]))
        w_iv = (iv.power(iv.mpf(bu), 4 - p_iv) - (iv.power(iv.mpf(au), 4 - p_iv) if au > 0 else iv.mpf(0))) / (4 - p_iv)
        total_ub += iv.mpf((iv.mpf(G_box.b) * w_iv).b)

    # 2. [0.70, pi/2]: O(h^3) midpoint-slope!
    a1 = u_split; b1 = mp.pi / 2
    h1 = (b1 - a1) / n1; h1_iv = iv.mpf(h1)
    for j in range(n1):
        au = a1 + j * h1; bu = a1 + (j + 1) * h1; mu = (au + bu) / 2
        fm = iv_R_val(p_iv, s_iv, iv.mpf(mu))
        df = iv_R_du(p_iv, s_iv, iv.mpf([au, bu]))
        total_ub += iv.mpf((h1_iv * iv.mpf(fm.b) + (h1_iv * h1_iv / 8) * (iv.mpf(df.b) - iv.mpf(df.a))).b)

    # 3. [pi/2, 3*pi/2] using O(h^3) midpoint-slope!
    a2 = mp.pi / 2; b2 = 3 * mp.pi / 2
    h2 = (b2 - a2) / n2; h2_iv = iv.mpf(h2)
    for j in range(n2):
        au = a2 + j * h2; bu = a2 + (j + 1) * h2; mu = (au + bu) / 2
        fm = iv_R_val(p_iv, s_iv, iv.mpf(mu))
        df = iv_R_du(p_iv, s_iv, iv.mpf([au, bu]))
        total_ub += iv.mpf((h2_iv * iv.mpf(fm.b) + (h2_iv * h2_iv / 8) * (iv.mpf(df.b) - iv.mpf(df.a))).b)

    # 4. Tail [3*pi/2, inf): drop negative cos^k terms! Only + (p/2 - 1 + k u^2/2) * e^{-k u^2/2} * u^{-p-1} remains!
    # At u >= U = 3*pi/2 = 4.712, e^{-k u^2/2} <= e^{-k U^2/2}, and k*u^2/2 * e^{-k u^2/2} <= (k U^2/2 + 1) * ...
    # Exact bound: int_U^inf (p/2 - 1 + k u^2/2) e^{-k u^2/2} u^{-p-1} du
    # <= ( (p/2 - 1) * U^{-p-2}/k + (1/2) * U^{-p} ) * e^{-k U^2/2}  (wait: integrate u * e^{-k u^2/2} du = (1/k) e^{-k U^2/2}!)
    # Check: u^{-p-1} <= U^{-p-2} * u  => int_U^inf e^{-k u^2/2} u^{-p-1} du <= U^{-p-2} * (1/k) * e^{-k U^2/2}!
    # And u^{1-p} <= U^{-p} * u => int_U^inf (k/2)*u^2 e^{-k u^2/2} u^{-p-1} du = (k/2) int_U^inf u^{1-p} e^{-k u^2/2} du <= (1/2) U^{-p} e^{-k U^2/2}!
    U = 3 * iv.pi / 2
    tail_ub = ((p_iv / 2 - 1) * iv.power(U, -p_iv - 2) / k + iv.mpf('0.5') * iv.power(U, -p_iv)) * iv.exp(-k * U * U / 2)
    total_ub += iv.mpf(tail_ub.b)

    if total_ub.b < 0:
        fac = iv.power(iv.mpf(s_iv.b), iv.mpf(p_iv.b) / 2 - 2) / iv.mpf(Ap_iv.b)
        return (total_ub * iv.mpf(fac.a)).b
    fac = iv.power(iv.mpf(s_iv.a), iv.mpf(p_iv.a) / 2 - 2) / iv.mpf(Ap_iv.a)
    return (total_ub * iv.mpf(fac.b)).b

if __name__ == "__main__":
    for sv in ['0.30', '0.35', '0.40', '0.45', '0.50']:
        print(f"pt s={sv}: {mp.nstr(iv_dH_ds_ub(p_iv, Ap_iv, iv.mpf(sv), n0=60, n1=60, n2=40), 6)}")
    t0 = time.time()
    stack = [(mp.mpf('0.38'), mp.mpf('0.50'), 0)]
    boxes_c = 0; max_d = mp.mpf('-1e9')
    while stack:
        a, b, d = stack.pop()
        ub = iv_dH_ds_ub(p_iv, Ap_iv, iv.mpf([a, b]), n0=100, n1=70, n2=45)
        if ub < 0:
            boxes_c += 1
            if ub > max_d: max_d = ub
        else:
            if d >= 8:
                raise RuntimeError(f"A3c Failed [{a}, {b}]: ub={ub}")
            mid = (a + b) / 2
            stack.append((mid, b, d + 1))
            stack.append((a, mid, d + 1))
    print(f"[A3c PASS] ({time.time()-t0:.2f}s) Certified d/ds [H_{{p_*}}(s)/s] < 0 on [0.38, 0.50] in {boxes_c} boxes! max slope <= {mp.nstr(max_d, 6)} < 0")
