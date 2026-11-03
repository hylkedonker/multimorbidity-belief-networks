from jax import lax, random, vmap
import jax.numpy as jnp
from jax.scipy.special import digamma, gammaln


def betaln(alpha):
    """Log of beta ln B(α) function, where B(α) = Γ(α_1),...,Γ(α_n) / Γ(α_1+...+α_n)."""
    return jnp.sum(gammaln(alpha), axis=-1) - gammaln(jnp.sum(alpha, axis=-1))


def betaln_approx(alpha):
    """Stirling approximation of the log of beta function."""
    n = alpha.shape[-1]
    alpha_0 = jnp.sum(alpha, axis=-1)
    p = alpha / alpha_0[..., jnp.newaxis]
    # ln B(α=α0 p) ≈ (n - 1)/2 [ln 2π - ln α0] - 1/2∑ ln pi + α0 ∑pi ln pi
    b = (
        (n - 1) / 2 * (jnp.log(2 * jnp.pi) - jnp.log(alpha_0))
        - 0.5 * jnp.log(p).sum(axis=-1)
        + alpha_0 * jnp.sum(p * jnp.log(p), axis=-1)
    )
    return b


def marginal_betaln_approx(a, b, alpha):
    """E_{c, p}[ln B(c * [p(1),...,p(n)])]

    where c ~ Gamma(a, b) and p ~ Dir(α).
    """
    n = alpha.shape[-1]
    alpha_0 = jnp.sum(alpha, axis=-1)
    p = alpha / alpha_0[..., jnp.newaxis]
    result = (
        (n - 1) / 2 * (jnp.log(2 * jnp.pi * b) - digamma(a) + 2 * a / (b * alpha_0))
        + digamma(alpha_0) * (n / 2 - a / b)
        + jnp.sum(digamma(alpha) * (a / b * p - 0.5), axis=-1)
    )
    return result


def _controlled_gamma_marginal_lnΓ(a, b, c_samples):
    """Use control variates to make Monte Carlo estimate of E_{c}[ln Γ(c)]

    with c ~ Gamma(a, b)
    """

    def _f_minus_g_region1(c):
        """Region: 0 < a/b < 1. Use ln Γ(c) - (-ln c) = ln Γ(c + 1)."""
        return gammaln(c + 1.0)

    def _avg_g_region1():
        """E[-ln x] = ln b - ψ(a) for x ~ Gamma(a, b)."""
        return jnp.log(b) - digamma(a)

    def _f_minus_g_region2(c):
        """Region: 1 <= a/b <= 2 (g = 0)."""
        return gammaln(jnp.where(mean < 1, 1.0, c))

    def _avg_g_region2():
        return 0.0

    def _f_minus_g_region3(c):
        """Region: a/b > 2. Subtract 1st-order Taylor expansion of ln Γ(c) around <c>."""
        c_safe = jnp.where(mean < 1, 1.0, c)
        return gammaln(c_safe) - (gammaln(mean) + (c_safe - mean) * digamma(mean))

    def _avg_g_region3():
        """E[ln Γ(<c>) + (c - <c>)ψ(<c>)] = ln Γ(<c>)."""
        return gammaln(mean)

    # g(c) = piecewise function.
    mean = a / b
    f_minus_g = lax.cond(
        mean < 1,
        _f_minus_g_region1,
        lambda c: lax.cond(mean > 2, _f_minus_g_region3, _f_minus_g_region2, c),
        c_samples,
    )
    avg_g = lax.cond(
        mean < 1,
        _avg_g_region1,
        lambda: lax.cond(mean > 2, _avg_g_region3, _avg_g_region2),
    )
    # E_{q(c)} [ln Γ(c)] ≈ E_{MC} [ln Γ(c)] - (E_{MC} [g] - E[g])
    return f_minus_g + avg_g


def _controlled_dirichlet_gamma_marginal_lnΓ(a, b, alpha, c_samples, p_samples):
    """Use control variates to make Monte Carlo estimate of E_{c,p} [ln Γ{a(i)}]

    where a(i) = cp(i), c ~ Gamma(a, b), and p ~ Dir(α).
    """
    # Broad to match p_samples.
    extra_dims = len(p_samples.shape) - 1
    c_samples = jnp.expand_dims(c_samples, axis=tuple(range(-extra_dims, 0)))
    c_samples = jnp.broadcast_to(c_samples, p_samples.shape)

    alpha_0 = jnp.sum(alpha, axis=-1, keepdims=True)
    mean = a / b * alpha / alpha_0
    cp_samples = c_samples * p_samples

    def _f_minus_g_region1(cp):
        """Region: 0 < a/b α(i)/α(0) < 1. Use ln Γ(cp) - (-ln cp) = ln Γ(cp + 1)."""
        return gammaln(cp + 1.0)

    def _avg_g_region1():
        """E[-ln c - ln p(i)] = ln b - ψ(a) + ψ[α(0)] - ψ[α(i)]

        x ~ Gamma(a, b), p ~ Dirichlet(alpha)."""
        return jnp.log(b) - digamma(a) + digamma(alpha_0) - digamma(alpha)

    def _f_minus_g_region2(cp):
        """Region: 1 <= a/b α/α(0) <= 2 (g = 0)."""
        return gammaln(cp)

    def _avg_g_region2():
        return jnp.full_like(mean, fill_value=0.0)

    def _f_minus_g_region3(c, p, cp):
        """Region: a/b α/α(0) > 2."""
        # 1st order Taylor expansion around <c>,<p(i)>:
        # g = ln Γ(<c><p(i)>) + (c - <c>)<p(i)>ψ(<c><p(i)>) + [p(i)
        #   - <p(i)>]<c>ψ(<c><p(i)>)
        g = (
            gammaln(mean)
            + (c - a / b) * alpha / alpha_0 * digamma(mean)
            + (p - alpha / alpha_0) * a / b * digamma(mean)
        )
        return gammaln(cp) - g

    def _avg_g_region3():
        """E[g] = ln Γ(<c><p(i)>) = ln Γ(a/b α(i)/α(0))"""
        return gammaln(mean)

    is_region1 = jnp.expand_dims(mean < 1, axis=0)
    is_region3 = jnp.expand_dims(mean > 2, axis=0)
    # Guard non-selected branches from `gammaln(0)` (`0 * -inf = nan` in backward).
    cp_not_r1 = jnp.where(is_region1, 1.0, cp_samples)
    f_minus_g = jnp.where(
        is_region1,
        _f_minus_g_region1(cp_samples),
        jnp.where(
            is_region3,
            _f_minus_g_region3(c_samples, p_samples, cp_not_r1),
            _f_minus_g_region2(cp_not_r1),
        ),
    )
    avg_g = jnp.where(
        is_region1,
        _avg_g_region1(),
        jnp.where(is_region3, _avg_g_region3(), _avg_g_region2()),
    )

    # E_{c,p} [ln Γ{cp(i)}] ≈ E_{MC} [ln Γ{cp(i)}] - (E_{MC}[g] - E[g]).
    return f_minus_g + avg_g


def sample_marginal_betaln(key, a, b, alpha, n_particles):
    """Monte Carlo sample E_{c, p}[ln B(c * [p(1),..., p(n)])] with control variates.

    E_{c, p}[ln B(c * [p(1),...,p(n)])]
    where c ~ Gamma(a, b), p ~ Dir(α) and B(x) = Γ(x_1),...,Γ(x_n) / Γ(x_1+...+x_n).

    Returns: Samples to be used for a Monte Carlo estimate.
    """
    key_c, key_p = random.split(key)
    c_samples = random.gamma(key_c, a, shape=[n_particles]) / b
    p_samples = random.dirichlet(key_p, alpha, shape=[n_particles, *alpha.shape[:-1]])

    ln_Γ_c = _controlled_gamma_marginal_lnΓ(a, b, c_samples)

    ln_Γ_cp = _controlled_dirichlet_gamma_marginal_lnΓ(
        a, b, alpha, c_samples, p_samples
    )
    ln_Γ_cp_sum = jnp.sum(ln_Γ_cp, axis=-1)

    # Expand ln_Γ_c to match ln_Γ_cp shape.
    if (extra_dims := len(ln_Γ_cp_sum.shape) - 1) > 0:
        ln_Γ_c = jnp.expand_dims(ln_Γ_c, axis=tuple(range(-extra_dims, 0)))
        ln_Γ_c = jnp.broadcast_to(ln_Γ_c, ln_Γ_cp_sum.shape)

    return ln_Γ_cp_sum - ln_Γ_c


def sample_marginal_kl_div_dirichlet(key, alpha, a, b, r, n_particles):
    """E_{c, p}[D_{KL}(q(x) || p(x|c*p))]

    where q(x) ~ Dir(α) and p(x) ~ Dir(x|c * p(1),...,c * p(n)),
    and c ~ Gamma(e_0, f_0) and p ~ Dir(r).
    """
    alpha_0 = jnp.sum(alpha, axis=-1)
    r_normalized = r / jnp.sum(r, axis=-1, keepdims=True)
    betaln_beta_samples = sample_marginal_betaln(key, a, b, r, n_particles)
    # Should alpha have another index, then broadcast after sampling so that we don't
    # sample more than necessary.
    if len(alpha.shape) > len(r.shape):
        betaln_beta_samples = jnp.broadcast_to(
            betaln_beta_samples[..., jnp.newaxis], (n_particles,) + alpha.shape[:-1]
        )

    kl_div_samples = (
        betaln_beta_samples
        - betaln(alpha)
        + (a / b - alpha_0) * digamma(alpha_0)
        + jnp.sum((alpha - a / b * r_normalized) * digamma(alpha), axis=-1)
    )
    return kl_div_samples


def marginal_kl_div_dirichlet_approx(alpha, a, b, r):
    """E_{c, p}[D_{KL}(q(x) || p(x))]

    where q(x) ~ Dir(α) and p(x) ~ Dir(x|c * p(1),...,c * p(n)),
    and c ~ Gamma(e_0, f_0) and p ~ Dir(r).
    """
    alpha_0 = jnp.sum(alpha, axis=-1)
    r_normalized = r / jnp.sum(r, axis=-1, keepdims=True)
    kl_div = (
        marginal_betaln_approx(a, b, r)
        - betaln(alpha)
        + (a / b - alpha_0) * digamma(alpha_0)
        + jnp.sum((alpha - a / b * r_normalized) * digamma(alpha), axis=-1)
    )
    return kl_div


def entropy_dirichlet(alpha):
    """Entropy of a Dirichlet distribution."""
    K = alpha.shape[-1]
    alpha_0 = jnp.sum(alpha, axis=-1)
    entropy = (
        betaln(alpha)
        + (alpha_0 - K) * digamma(alpha_0)
        - jnp.sum((alpha - 1) * digamma(alpha), axis=-1)
    )
    return entropy


def cross_entropy_dirichlet(alpha, beta):
    """Cross-entropy between two Dirichlet distributions.

    - E_{q(x)}[ln p(x)]]

    where q(x) ~ Dir(α) and p(x) ~ Dir(β).
    """
    K = beta.shape[-1]
    assert beta.shape == alpha.shape
    beta_0 = jnp.sum(beta, axis=-1)
    alpha_0 = jnp.sum(alpha, axis=-1)
    cross_entropy = (
        betaln(beta)
        + (beta_0 - K) * digamma(alpha_0)
        - jnp.sum((beta - 1) * digamma(alpha), axis=-1)
    )
    return cross_entropy


def entropy_gamma(alpha, beta):
    """Entropy of a Gamma distribution."""
    return alpha - jnp.log(beta) + gammaln(alpha) + (1 - alpha) * digamma(alpha)


def cross_entropy_gamma(a, b, alpha, beta):
    """Cross entropy between two Gamma distributions.
    - E_{q(x)}[ln p(x)]
    where q(x) ~ Gamma(a, b) and p(x) ~ Gamma(α, β).
    """
    cross_entropy = (
        gammaln(alpha)
        + alpha * (jnp.log(b) - jnp.log(beta))
        - (alpha - 1) * digamma(a)
        - jnp.log(b)
        + a / b * beta
    )
    return cross_entropy


def kl_div_dirichlet(alpha, beta):
    """Kullback-Leibler divergence between two Dirichlet distributions.

    D_{KL}(q(x) || p(x)) = E_{q(x)}[ln q(x) - ln p(x)]

    where q(x) ~ Dir(α) and p(x) ~ Dir(β).
    """
    if alpha.shape != beta.shape:
        alpha, beta = jnp.broadcast_arrays(alpha, beta)

    alpha_0 = jnp.sum(alpha, axis=-1)
    beta_0 = jnp.sum(beta, axis=-1)
    kl_div = (
        betaln(beta)
        - betaln(alpha)
        + (beta_0 - alpha_0) * digamma(alpha_0)
        + jnp.sum((alpha - beta) * digamma(alpha), axis=-1)
    )
    return kl_div


def kl_div_gamma(a, b, alpha, beta):
    """Kullback-Leibler divergence between two Gamma distributions.

    D_{KL}(q(x) || p(x)) = E_{q(x)}[ln q(x) - ln p(x)]

    where q(x) ~ Gamma(a, b) and p(x) ~ Gamma(α, β).
    """
    kl_div = (
        alpha * (jnp.log(b) - jnp.log(beta))
        + (gammaln(alpha) - gammaln(a))
        + (a - alpha) * digamma(a)
        + a * (beta / b - 1)
    )
    return kl_div


def dirichlet_covariance(alpha):
    alpha_0 = jnp.sum(alpha, axis=-1, keepdims=True)
    p = alpha / alpha_0
    return (jnp.diag(p) - jnp.outer(p, p)) / (alpha_0 + 1)


def dirichlet_2nd_moment(alpha):
    p = alpha / jnp.sum(alpha, axis=-1, keepdims=True)
    return dirichlet_covariance(alpha) + jnp.outer(p, p)


def activation_moments(alpha, beta):
    """Average and variance of activation a(i,j) = ∑ h(i,k) w(k,j)

    where,

    h(i) ~ Dirichlet(α),
    w(k) ~ Dirichlet[β(k)].
    """
    h_cov = dirichlet_covariance(alpha)
    hi_hj = dirichlet_2nd_moment(alpha)
    wki_wkj = vmap(dirichlet_2nd_moment)(beta)
    wki_wki = jnp.diagonal(wki_wkj, axis1=-2, axis2=-1)
    h_i = alpha / jnp.sum(alpha)
    w_kj = beta / jnp.sum(beta, axis=-1, keepdims=True)

    # Project onto the diagonal.
    n_components = len(alpha)
    P_eye = jnp.eye(n_components)
    hi_hi = P_eye * hi_hj
    on_diagonal = jnp.sum(hi_hi @ wki_wki, axis=0) - h_i**2 @ w_kj**2

    off_diagonal_kj = w_kj * (((1 - P_eye) * h_cov) @ w_kj)
    off_diagonal = jnp.sum(off_diagonal_kj, axis=0)
    var_a = on_diagonal + off_diagonal
    avg_a = h_i @ w_kj
    return avg_a, var_a


def concentration_moments(a, b, alpha, beta):
    """Average and variance of activation z(i,j) = c ∑ h(i,k) w(k,j)

    where,

    c ~ Gamma(a,b),
    h(i) ~ Dirichlet(α),
    w(k) ~ Dirichlet[β(k)].
    """
    avg_a, var_a = activation_moments(alpha, beta)
    avg_c = a / b
    var_c = a / b**2
    avg_z = avg_c * avg_a
    var_z = avg_c**2 * var_a + avg_a**2 * var_c + var_a * var_c
    return avg_z, var_z
