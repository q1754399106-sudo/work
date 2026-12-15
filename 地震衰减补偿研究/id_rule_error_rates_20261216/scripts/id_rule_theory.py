"""ID-Rule v1.0 analytic misjudgement rates (theory module, standard library only).

Model M (see THEORY_ZH.md):
  eta_hat = eta + delta + mean_b(e_b),  e_b ~ N(0, sigma^2), corr(e_b, e_b') = rho
  jackknife SE (delete-one, linearised) = sd(e_b) / sqrt(B)
ID-Rule v1.0 (uq_rtm_p3_rev_20261209/scripts/p3_rev_utils.m L144-L171):
  ON  <=>  C1 beta_ols < 0  &  C2 1/600 < eta_hat < 1/30  &  C3 jk_mean - t_{B-1,0.975} jk_se > 0  &  C4 beta_huber < 0
Under M (linearised, Gaussian) C1 and C4 are implied by C3, so
  P_ON = P( max(L, t* s_hat) < eta_hat < U ).
"""
import math

B_DEFAULT = 8
L_DEFAULT = 1.0 / 600.0
U_DEFAULT = 1.0 / 30.0

# Student t 0.975 quantiles copied from p3_rev_utils.m student_t_975 (df = 1..)
_T975 = [12.706204736432095, 4.302652729911275, 3.182446305284263, 2.7764451051977987,
         2.5705818366147395, 2.4469118487916806, 2.3646242510102993, 2.3060041350333704,
         2.2621571627409915, 2.2281388519649385]


def t975(df):
    return _T975[df - 1]


def norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def c_factor(rho, B=B_DEFAULT):
    """Ratio sqrt(Var(mean)) / E-scale of jackknife SE under equicorrelation rho."""
    return math.sqrt((1.0 + (B - 1) * rho) / (1.0 - rho))


def _s_density(s, nu):
    """Density of S = sqrt(V/nu), V ~ chi2(nu)."""
    if s <= 0.0:
        return 0.0
    v = nu * s * s
    log_chi = (nu / 2.0 - 1.0) * math.log(v) - v / 2.0 - (nu / 2.0) * math.log(2.0) - math.lgamma(nu / 2.0)
    return 2.0 * nu * s * math.exp(log_chi)


def _simpson(fun, a, b, n=4000):
    if n % 2:
        n += 1
    h = (b - a) / n
    acc = fun(a) + fun(b)
    for i in range(1, n):
        acc += (4.0 if i % 2 else 2.0) * fun(a + i * h)
    return acc * h / 3.0


def p_on(eta, delta, tau, rho=0.0, B=B_DEFAULT, L=L_DEFAULT, U=U_DEFAULT, n=4000):
    """Exact P(ON) under model M.

    eta, delta : true 1/Q and common bias (same units as tau, i.e. 1/Q)
    tau        : sd of eta_hat  (sqrt(Var(mean_b e_b)))
    rho        : between-block correlation of e_b
    """
    nu = B - 1
    c = c_factor(rho, B)
    ts = t975(nu)
    lam = (eta + delta) / tau
    zl = L / tau - lam
    zu = U / tau - lam

    def integrand(s):
        lo = max(zl, (ts / c) * s - lam)
        if lo >= zu:
            return 0.0
        return _s_density(s, nu) * (norm_cdf(zu) - norm_cdf(lo))

    return _simpson(integrand, 0.0, 6.0, n)


def ols_slope_lnf(f1, f2, df=0.25):
    """g = OLS slope of ln f against f on the discrete grid f1:df:f2 (the code's fit grid)."""
    m = int(round((f2 - f1) / df)) + 1
    fs = [f1 + i * df for i in range(m)]
    mx = sum(fs) / m
    ys = [math.log(f) for f in fs]
    my = sum(ys) / m
    sxy = sum((x - mx) * (y - my) for x, y in zip(fs, ys))
    sxx = sum((x - mx) ** 2 for x in fs)
    return sxy / sxx


def colour_bias(dbeta_res, dbeta_anc, q_band, psae_band, K, df=0.25):
    """Common bias in eta_hat from reflectivity colour |R| ~ f^beta_c.

    eta_hat = -(slope_q(ln S_res) - slope_psae(ln S_anc)) / K, so a reservoir colour beta_res and an anchor
    colour beta_anc add  -(beta_res * g_q - beta_anc * g_psae) / K.
    """
    gq = ols_slope_lnf(q_band[0], q_band[1], df)
    gp = ols_slope_lnf(psae_band[0], psae_band[1], df)
    return -(dbeta_res * gq - dbeta_anc * gp) / K


def colour_bias_dbc(dbc, q_band, psae_band, K, df=0.25):
    """Bias for a pure deep-minus-shallow colour difference dbc (anchor colour 0, reservoir colour dbc)
    plus the band-mismatch term is reported separately via colour_bias()."""
    return colour_bias(dbc, 0.0, q_band, psae_band, K, df)


def p_on_prior(eta, tau, dbc_mu, dbc_sd, g, K, rho=0.0, n_q=81):
    """P(ON) averaged over a Gaussian prior on the colour difference Delta beta_c (bias = -g*dbc/K)."""
    if dbc_sd == 0.0:
        return p_on(eta, -g * dbc_mu / K, tau, rho)
    # Gauss-Hermite-free: Simpson over +-6 sd
    def f(z):
        dbc = dbc_mu + dbc_sd * z
        w = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        return w * p_on(eta, -g * dbc / K, tau, rho, n=800)
    return _simpson(f, -6.0, 6.0, n_q - 1 if (n_q - 1) % 2 == 0 else n_q)


def critical_dbc(K, g, L=L_DEFAULT):
    """Colour difference whose bias equals the 1/600 floor: -g*dbc/K = L  ->  dbc* = -K*L/g."""
    return -K * L / g


def mde(tau, rho=0.0, power=0.8, delta=0.0, lo=0.0, hi=0.05):
    """Smallest eta with P_ON >= power (bisection), given bias delta."""
    if p_on(hi, delta, tau, rho) < power:
        return float('nan')
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if p_on(mid, delta, tau, rho) >= power:
            hi = mid
        else:
            lo = mid
    return hi
