"""Variational infernce blocks containing the model-surrogate pair together.

This allows the ELBO terms to be worked out partially, or completely, analytically in
terms of Kullback-Leibler divergences.
"""

import operator

from jax import lax, random, tree, vmap
from jax.nn import softmax
import jax.numpy as jnp
from jax.numpy import exp, newaxis
from jax.scipy.special import digamma, logsumexp
from jaxtyping import Array, Float, PyTree
from flax import nnx
import numpy as np

from omninomial_belief_net.math_utils import (
    kl_div_dirichlet,
    kl_div_gamma,
    sample_marginal_kl_div_dirichlet,
)
from omninomial_belief_net.nets import MLP
from omninomial_belief_net.tree_utils import (
    sum_leaves,
    tree_full_like,
)
from omninomial_belief_net.utils import ArraySlot

default_initializer = nnx.initializers.truncated_normal()


Scalar = Float[Array, ""]


class MLP(nnx.Module):
    """Vanilla neural network with layer norm and relu activations."""

    def __init__(
        self,
        in_features: int,
        hidden_units: tuple[int],
        *,
        rngs: nnx.Rngs,
        use_bias: bool = True,
        kernel_init: callable = nnx.initializers.glorot_normal(),
    ):
        """
        Args:
            in_features: Number of features coming into the model.
            hidden_units: Per layer, the number of hidden units.
            use_bias: Whether to add a bias to the output (last layer).
            kernel_init: Initialization of parameters.

        N.B.
        In flow networks, the output of the conditioner network in an affine
        transformation is exponentiated to scale the variables. That is,

        z -> x = exp[a] z + b.

        To prevent exponential growth when applying multiple affine transformation in
        sequence, use norm-preserving weight initialization: orthogonal kernel.
        """
        self.hidden_units = hidden_units
        dims = (in_features,) + hidden_units
        kwargs = {
            "use_bias": use_bias,
            "kernel_init": kernel_init,
            # "bias_init": nnx.initializers.zeros,
            "rngs": rngs,
        }
        layers = []
        for din, dout in zip(dims[:-2], dims[1:-1]):
            layers.extend([nnx.Linear(din, dout, **kwargs), nnx.relu])
        layers.append(
            nnx.Linear(
                hidden_units[-2],
                hidden_units[-1],
                bias_init=nnx.initializers.zeros,
                **kwargs,
            )
        )
        self.neural_net = nnx.Sequential(*layers)

    def __call__(self, x):
        return self.neural_net(x)


class CapLayer(nnx.Module):
    """Top layer of multinomial belief network and corresponding surrogate `q`.

    Joint likelihood:

    p(h,r,c) = p(h|c,r) p(c) p(r)

    r ~ Dirichlet(γ_0/N),
    c ~ Gamma(e_0, f_0),
    h ~ Dirichlet(c r).

    Surrogate distributions:

    q(r,c,h) = q(r)q(c)q(h).

    The distributions are the same as in the prior:
    r ~ Dirichlet(r_conc),
    c ~ Gamma(c_a, c_b),
    h ~ Dirichlet[h_conc].
    """

    def __init__(
        self,
        n_components: int,
        *,
        dataset_size: int,
        rngs: nnx.Rngs,
        γ_0: float = 1.0,
        e_0: float = 1.0,
        f_0: float = 1.0,
        n_particles: int = 64,
    ):
        """
        Args:
            n_components: Number of hidden units coming out of module.
            dataset_size: Number of training examples in the full dataset.
            γ_0: Number of "pseudo counts" for uniform prior on `r`.
            e_0/f_0: Shape/rate hyperparameter of inverse scale `c`.
            n_particles: Number of samples to draw to make Monte Carlo estimates.
        """
        self.dataset_size = dataset_size
        self.n_particles = n_particles
        self.n_components = n_components
        self.γ_0, self.e_0, self.f_0 = γ_0, e_0, f_0

        # q(r) = Dirichlet(r_conc).
        a_r = jnp.full([self.n_components], fill_value=self.γ_0 / self.n_components)
        self.ln_r_conc = nnx.Param(jnp.log(rngs.params.dirichlet(a_r) * self.γ_0))

        # q(c) = Gamma(c_a, c_b), initialized near the prior Gamma(e_0, f_0)
        # so E_q[c] = c_a / c_b ≈ e_0 / f_0 (with 1/scale variance around e_0).
        scale = 100.0
        ln_c_a = rngs.loggamma(scale * e_0) - jnp.log(scale)
        self.ln_c_a = nnx.Param(ln_c_a)
        self.ln_c_b = nnx.Param(jnp.log(f_0))

    def __call__(self, ln_h_conc, *, rngs: nnx.Rngs):
        """Make a Monte Carlo estimate of D_KL(q || p).

        Returns:
            KL divergence between model and guide, normalized by dataset.
        """
        # p(r) = Dirichlet(γ_0/N),
        a_r = jnp.full([self.n_components], fill_value=self.γ_0 / self.n_components)

        # E_{q(r)}[ln p(r) - ln q(r)] = -D_KL[q(r) || p(r)].
        r_conc = exp(self.ln_r_conc)
        kl_div_r = kl_div_dirichlet(r_conc, a_r)

        # E_{q(c)}[ln p(c) - ln q(c)] = -D_KL[q(c) || p(c)].
        # q(c) = Gamma(c_a, c_b).
        c_shape, c_rate = exp(self.ln_c_a), exp(self.ln_c_b)
        kl_div_c = kl_div_gamma(c_shape, c_rate, self.e_0, self.f_0)

        # E_{q(r,h,c)}[ln p(h|c r) - ln q(h|α)] = -E_{q(r,c)}[D_KL{q(h|α) || p(h|c r)}].
        # q(h) = Dirichlet(h | h_conc).
        alpha = jnp.exp(ln_h_conc)
        # Make Monte Carlo estimate of outer average.
        # Average over Monte Carlo samples "z" and sum over batch "b".
        kl_div_h_samples = sample_marginal_kl_div_dirichlet(
            rngs.monte_carlo(),
            alpha,
            c_shape,
            c_rate,
            r_conc,
            self.n_particles,
        )
        # Average over Monte Carlo samples "z".
        assert kl_div_h_samples.shape == (self.n_particles, len(ln_h_conc))
        kl_div_h = jnp.mean(kl_div_h_samples, axis=0)
        # Sum over all records, and divide by dataset size (= average).
        kl_div_local = jnp.mean(kl_div_h)
        kl_div_global = (kl_div_r + kl_div_c) / self.dataset_size
        kl_div = kl_div_local + kl_div_global

        return kl_div


class BottomWeightLayer(nnx.Module):
    """Weights of the bottom omninomial belief layer.

    Likelihood:
      p(w|η) = p[w(f=1,k)],...,p[w(f=F,k)]
      w(f,k) ~ Dirichlet[η,...,η].

    f: multinomial index 1,...,F.
    k: topic index 1,...,K=`n_components`.

    Surrogate:
      q(w|β) = q[w(f=1)] ... q[w(f=F)].
      w(f,k) ~ Dirichlet[β(f,k)].

    The weights w are a PyTree of Dirichlet distributions with leaves indexed by f. The
    pytree structure mirrors that of the data x.
    """

    def __init__(
        self,
        n_components: int,
        *,
        dataset_size: int,
        x_template: PyTree[Array],
        η: PyTree | float | tuple = 1.0,
        rngs: nnx.Rngs,
    ):
        """
        Args:
            n_components: Number of topics K.
            dataset_size: Number of training examples in the full dataset.
            η: Hyperparameter of prior bottom layer: w(k,f) ~ Dir[η].
            x_template: Training data PyTree used to infer shapes and total counts `x_0`.
        """
        self.n_components = n_components
        self.dataset_size = dataset_size
        x_0 = tree.map(jnp.sum, x_template)
        assert tree.all(tree.map(lambda n: n > 0, x_0))
        self.x_0 = nnx.Variable(nnx.State(x_0))

        # Each leaf corresponds to multinomial index f, with a different number of
        # features.
        w_template = tree.map(
            lambda x: ArraySlot([n_components, x.shape[-1]]), x_template
        )

        # p[w(f,k)] = Dirichlet[η(f,k)].
        if isinstance(η, (float, tuple)):
            eta_tree = tree_full_like(w_template, jnp.array(η))
        else:
            eta_tree = tree.map(jnp.asarray, η)
        self.η = nnx.Variable(nnx.State(eta_tree))

        # q[w(f,k)] = Dirichlet[β(f,k)], initialized near the prior with
        # broken symmetry while avoiding softmax boundary saturation.
        scale = 5.0
        a_gamma = jnp.full((n_components, 1), scale)
        self.gamma = nnx.Param(rngs.params.loggamma(a_gamma))

        vals, treedef = tree.flatten(w_template)
        keys = random.split(rngs.params(), num=len(vals))
        key_tree = tree.unflatten(treedef, keys)
        xi = tree.map(
            lambda k, e: jnp.log(e) + random.loggamma(k, jnp.full_like(e, scale)),
            key_tree,
            self.η.get_value(),
        )
        self.xi: PyTree[Float[Array, "g ..."]] = nnx.Param(
            # Wrap in State to make immutable pytree for nnx.grad.
            nnx.State(xi)
        )

    def _w_conc(self):
        """`β` for `q(w) = Dir(β)`, with `β_0 = η_0 + x_0`."""
        p_k = softmax(self.gamma, axis=0)
        return tree.map(
            lambda η, x_0, ξ: η + x_0 * p_k * softmax(ξ, axis=-1),
            self.η.get_value(),
            self.x_0.get_value(),
            self.xi.get_value(),
        )

    def __call__(self):
        """Compute KL divergence between model and guide and expose concentration."""
        # 1) Use closed-form expression of ELBO term.
        # E_{q(w)}[ln p(w) - ln q(w)] = -D_KL[q(w) || p(w)].
        betas = self._w_conc()
        kl_w_fk = tree.map(kl_div_dirichlet, betas, self.η.get_value())

        # 2) Combine likelihoods of different multinomials (indexed by f).
        kl_w_k = sum_leaves(kl_w_fk)

        # 3) Aggregate likelihood over (independent) topics (index by k).
        kl_div_weights = jnp.sum(kl_w_k, axis=0) / self.dataset_size
        return kl_div_weights, betas


class DirichletLayer(nnx.Module):
    """Intermediate layer composed of weights, scale, and hidden units.

    Joint likelihood:

    a(t+1) = h(t+1) w(t+1)
    p[h(t),w(t+1),c(t+1) | h(t+1) ] = p[ h(t)|c(t+1) a(t+1) ] p[ c(t+1) ] p[ w(t+1) ],

    where

    w(t+1) ~ Dirichlet(η),
    c(t+1) ~ Gamma(e_0, f_0),
    h(t) ~ Dirichlet[h(t+1) w(t+1) c(t+1)].

    Surrogate:
    c(t+1) ~ Gamma[c(t+1) | c_a, c_b),
    w(t+1) ~ Dirichlet( w(t+1) | β(t+1) ).
    h(t) ~ Dirichlet[ h(t) | α(t) ].
    """

    def __init__(
        self,
        n_components_in: int,
        n_components_out: int,
        *,
        dataset_size: int,
        rngs: nnx.Rngs,
        η: float = 1.0,
        e_0: float = 1.0,
        f_0: float = 1.0,
        n_particles: int = 64,
    ):
        f"""
        Args:
            n_components_in/out: Number of topics k coming in/out of this layer.
            dataset_size: Number of training examples in the full dataset.
            η: Concentration hyperparameter of weights.
            e_0/f_0: Shape/rate corresponding to gamma-distributed scale.
            n_particles: Number of samples to draw to make Monte Carlo estimates.
        """
        self.n_components_in, self.n_components_out = n_components_in, n_components_out
        self.η, self.e_0, self.f_0 = η, e_0, f_0
        self.n_particles = n_particles
        self.dataset_size = dataset_size

        # q(c) = Gamma(c_a, c_b).
        self.ln_c_a = nnx.Param(default_initializer(rngs.params(), shape=()))
        self.ln_c_b = nnx.Param(default_initializer(rngs.params(), shape=()))

        # q(w) = Dirichlet(w|β).
        self.ln_betas: Float[Array, "h2 h1"]
        w_shape = (self.n_components_in, self.n_components_out)
        self.ln_betas = nnx.Param(default_initializer(rngs.params(), w_shape))

    def __call__(
        self,
        ln_alphas_tp1: Float[Array, "b h2"],
        ln_alphas_t: Float[Array, "b h1"],
        *,
        rngs: nnx.Rngs,
    ) -> float:
        """Sample latent states and estimate D_KL{q[c,w,h] || p[c,w,h|h_in,e_0,f_0,η)]}.

        Args:
            ln_alphas_tp1: Concentration parameter ln α(t+1) of surrogate of hidden units
                coming into the module from the layer above.
            ln_alphas_t: ln α(t) corresponding to q[ h(t) ] = Dirichlet[ h(t) | α(t) ]

        Returns:
            Kullback-Leibler divergence between model and guide, normalized by dataset
                size.
        """
        m_samples = len(ln_alphas_tp1)

        # p(c) = Gamma(e_0, f_0),
        c_shape = exp(self.ln_c_a)
        c_rate = exp(self.ln_c_b)
        # E_{q(c)}[ln p(c) - ln q(c)] = -D_KL[q(c|c_a, c_b) || p(c|e_0, f_0)].
        kl_div_c = kl_div_gamma(c_shape, c_rate, self.e_0, self.f_0)

        # c ~ Gamma(c_shape, c_rate).
        ln_c_samples: Float[Array, "z"]
        ln_c_samples = rngs.monte_carlo.loggamma(c_shape, shape=(self.n_particles,))
        c_samples = exp(ln_c_samples - self.ln_c_b)

        # p(w) = Dirichlet(η),
        w_shape = (self.n_components_in, self.n_components_out)
        etas = jnp.full(w_shape, fill_value=self.η)

        # E_{q(w)}[ln p(w) - ln q(w)] = -D_KL[q(w|β) || p(w|η)].
        betas = exp(self.ln_betas)
        kl_div_w_k = kl_div_dirichlet(betas, etas)
        kl_div_weights = jnp.sum(kl_div_w_k, axis=0)

        # w ~ q(w|β).
        weight_samples: Float[Array, "z h2 h1"]
        weight_samples = rngs.monte_carlo.dirichlet(
            betas, shape=[self.n_particles, self.n_components_in]
        )

        # p(h) = Dirichlet(h | c activation),
        alphas_tp1 = exp(ln_alphas_tp1)
        h_in = rngs.monte_carlo.dirichlet(
            alphas_tp1, shape=(self.n_particles, m_samples)
        )
        activation = h_in @ weight_samples
        hidden_concentration = c_samples[:, newaxis, newaxis] * activation

        # q[ h(t) ] = Dirichlet[ h(t) | α(t) ].
        alphas_t = jnp.exp(ln_alphas_t)

        # E_{q(w,h,c)}[ln p(h|c w) - ln q(h|α)]
        #   = -E_{q(w,c)}[ D_KL{q(h|h_α) || p(h|c w)} ].
        kl_div_dir_fn = vmap(kl_div_dirichlet, in_axes=[None, 0])
        kl_div_h_samples = kl_div_dir_fn(alphas_t, hidden_concentration)
        # Average over Monte Carlo samples "z" and sum over batch "b".
        kl_div_h = jnp.mean(kl_div_h_samples, axis=0)

        kl_div_global = (kl_div_c + kl_div_weights) / self.dataset_size
        kl_div_local = jnp.mean(kl_div_h)
        kl_div = kl_div_global + kl_div_local
        return kl_div


class AmortizedOmninomialBelief(nnx.Module):
    """Multinomial belief network with multiple multinomial variables.

    Each multinomial leaf (index f) has a separate "vocabulary", and factorises over
    topics:

    Likelihood:
        p(x, z, h[1], w[1], ..., h[T], w[T], c[T], r, c[T+1])
            = p(x|z, w[1]) p(z|h[1]) p(w[1]) p(h[1]|a[2] c[2]), ..., p(h[T]|r c[T+1])
            * p(c[T+1]) p(r).

        x(i,f) ~ Mult[z(i,f), w(i,f)],
        z(i,f) ~ Mult[n(i,f), h(i,f)],

        Higher layers are recursively defined for t=1,...,T like in the multinomial
        belief network:

        w[t](k,f) ~ Dir[η_t],               (hyperparam: η_t)
        a[t+1] = h[t+1] w[t+1],
        h[t](i) ~ Dir{c[t+1] * a[t+1](i)},
        c[t] ~ Gamma(e_0, f_0),             (hyperparam: e_0, f_0)

        Top most activation:
        r ~ Dirichlet(γ_0/K[T]).            (hyperparam: γ_0)


    i: sample index.
    j: feature index.
    k: topic index.
    f: multinomial index 1,...,F.
    """

    def __init__(
        self,
        hidden_layers: tuple[int, ...],
        amortize_layers: tuple[int, ...],
        dataset_size: int,
        rngs: nnx.Rngs,
        x_template: PyTree,
        η_1: PyTree[Float[Array, "h1 ..."]] | float = 1.0,
        η_2: float = 1.0,
        γ_0: float = 1.0,
        e_0: float = 1.0,
        f_0: float = 1.0,
        n_particles: int = 64,
    ):
        """Construct network.

        Args:
            hidden_layers: Model architecture: first element of tuple is top layer,
                last element is bottom.
            amortize_layers: Layer sizes of amortisation inference network. This network
                uses the data `x` to infer the concentration of the Dirichlet
                distributed hidden units.
            dataset_size: Number of training examples in the full dataset.
            η_1: Prior bottom layer: w[1](k,f) ~ Dir[η_1].
            η_2: Prior layers t>1: w[t](k,f) ~ Dir[η_t].
            γ_0: Prior for `r` in `cap_layer`: r ~ Dirichlet(γ_0/N).
            e_0/f_0: Shape/rate hyperparameter of prior for variance modulators c[t].
            n_particles: Number of samples to draw to make Monte Carlo estimates.
        """
        self.η_2 = η_2
        self.γ_0, self.e_0, self.f_0 = γ_0, e_0, f_0
        self.hidden_layers = hidden_layers
        self.amortize_layers = amortize_layers
        config = {
            "e_0": self.e_0,
            "f_0": self.f_0,
            "dataset_size": dataset_size,
            "rngs": rngs,
            "n_particles": n_particles,
        }

        hidden_units_amortiser = self.amortize_layers + (sum(self.hidden_layers),)
        n_features = tree.reduce(
            operator.add, tree.map(lambda x: x.shape[-1], x_template)
        )
        self.amortiser = MLP(n_features, hidden_units=hidden_units_amortiser, rngs=rngs)

        # Number of layers in the network.
        T = len(self.hidden_layers)

        # Top most layer.
        K_T = self.hidden_layers[0]
        self.cap_layer = CapLayer(K_T, γ_0=self.γ_0, **config)

        # Intermediate layers.
        self.dirichlet_layers = nnx.List(
            DirichletLayer(K_tp1, K_t, η=self.η_2, **config)
            for K_tp1, K_t in zip(self.hidden_layers[:-1], self.hidden_layers[1:])
        )

        # Bottom layer.
        K_1 = self.hidden_layers[T - 1]
        config = {"η": η_1, "dataset_size": dataset_size, "rngs": rngs}
        self.bottom_layer = BottomWeightLayer(K_1, x_template=x_template, **config)

    def _h_conc(self, logits, n_obs):
        """`α` for `q(h) = Dir(α)`, with `α_0 = E_q[c] + N`."""
        c_mean = exp(self.cap_layer.ln_c_a - self.cap_layer.ln_c_b)
        r_mean = softmax(self.cap_layer.ln_r_conc)
        # At the optimum ∂L/∂α = 0, so the indirect gradient wrt `c` and `r`
        # vanishes. Stop gradient away from the optimum so `c` and `r` are
        # updated only via `CapLayer` rather than compensating for `logits`.
        a_k = lax.stop_gradient(c_mean * r_mean)
        return a_k + n_obs * softmax(logits, axis=-1)

    def _amortize(self, x) -> list:
        """Run inference network."""
        # The neural net needs a matrix instead of a PyTree: concatenate leafs to form
        # features.
        x_flat = tree.reduce_associative(lambda *x: jnp.concatenate(x, axis=1), x)
        local_logits = self.amortiser(x_flat)
        cut_indices = np.cumsum(self.hidden_layers[:-1])
        logits_per_layer = jnp.split(local_logits, cut_indices, axis=1)
        n_obs = jnp.sum(x_flat, axis=-1, keepdims=True)
        logits_per_layer[-1] = jnp.log(self._h_conc(logits_per_layer[-1], n_obs))
        return logits_per_layer

    def transform(self, x: PyTree):
        """Transform data into hidden units of the lowest layer."""
        *_, logits_h1 = self._amortize(x)
        return softmax(logits_h1)

    def __call__(self, x_batch, *, rngs: nnx.Rngs):
        """Compute evidence lower bound.

        Args:
            x_batch: A PyTree of observed count data. Each leaf (multinomial index f, see
                above) corresponds to a separate multinomial variable (with same number
                of examples, but possible different number of features).
        """
        logits_per_layer = self._amortize(x_batch)
        kl_div_cap = self.cap_layer(logits_per_layer[0], rngs=rngs)

        kl_div_intermed: Scalar = 0.0
        for i, layer in enumerate(self.dirichlet_layers, start=1):
            kl_div_layer = layer(
                logits_per_layer[i - 1], logits_per_layer[i], rngs=rngs
            )
            kl_div_intermed += kl_div_layer

        # The concentration parameter β of surrogate:
        # q[w(k,f)] = Dirichlet(w(k,f)|β(k,f)].
        betas: PyTree[Float[Array, "g ..."]]
        # Sum over k and f: D_KL{q[w(k,f)] || p[w(k,f)]}.
        kl_div_weights: Scalar
        kl_div_weights, betas = self.bottom_layer()

        # E_{q}[ D_KL{q(z) || p(z|h)} ]
        #   = E_{q}[ln q(z) ] - E_{q}[ln p(z|h)].
        #   = ∑ x(i,j) E_{q}[ D_KL{φ(i,j) || h(i)} ]
        #   = ∑ x(i,j) ∑ φ(i,j,k) [E_{q}[ ln h(i,k) ] - ln φ(i,j,k)].
        #   = ∑ x(i,j) ∑ φ(i,j,k) E_{q}[Ψ[a(i,k)] - Ψ(∑a(i,k)] - ln φ(i,j,k)].
        #
        # where,
        #
        # h(i) ~ Dir[h(i)|{a(i,1),...,a(i,K)}],
        # q[z(i,t) = k] = φ(i,j,k) for x(i,t) = j.
        #
        # i: sample index.
        # t: element index in sample i [t=1,...,n(i)].
        # j: feature index.
        # k: topic index.

        def _dirichlet_expectation_ln_x(alpha):
            """<ln x(i)> where {x(1), ..., x(n)} ~ Dirichlet(alpha)"""
            return digamma(alpha) - digamma(jnp.sum(alpha, axis=-1, keepdims=True))

        # w(k) ~ Dirichlet[w(k)|{β(k,1),...,β(k,n)}]
        # E_w[ ln w(k,j) ] = Ψ[β(k,j)] - Ψ(∑β(k,j)).
        avg_ln_w = tree.map(_dirichlet_expectation_ln_x, betas)

        # E_h[ ln h(i,k) ] = Ψ[a(i,k)] - Ψ(∑a(i,k)).
        alphas_1 = jnp.exp(logits_per_layer[-1])
        avg_ln_h = _dirichlet_expectation_ln_x(alphas_1)

        # By backsubstituting the solution of φ(i,j,k) into the ELBO, and cancelling
        # terms
        #
        # ln p(x,z) - ln q(z) = ∑ x(i,j) ln Z(i,j).
        #
        # where Z(i,j) is the normalizing constant of φ(i,j,k).
        logits_phi = tree.map(
            lambda x: avg_ln_h[:, None, :] + x.transpose()[None, ...], avg_ln_w
        )
        ln_Z = tree.map(lambda x: logsumexp(x, axis=-1), logits_phi)
        # Sum over multinomial leaves.
        likelihood = sum_leaves(
            tree.map(lambda x, y: jnp.sum(x * y, axis=-1), x_batch, ln_Z)
        )
        # Sum over examples i and divide by dataset size (= average).
        likelihood_per_example = jnp.mean(likelihood, axis=0)

        # Evidence lower bound (ELBO):
        # E_q[ln p(x|z)p(z) - ln q(z)] = E_q[ln p(x|z)] - D_KL[q(z) || p(z)].
        kl_div_per_example = kl_div_cap + kl_div_weights + kl_div_intermed
        elbo = likelihood_per_example - kl_div_per_example
        return elbo

    def predict_proba(self, x):
        """Predict average multinomial probabilities."""
        _, betas = self.bottom_layer()
        weights_avg: PyTree[Float[Array, "z g ..."]] = tree.map(
            lambda b: b / b.sum(axis=-1, keepdims=True), betas
        )
        hidden_avg = self.transform(x)
        # Activation: a(i,f,j) = ∑ h(i,k) w(k,f,j)
        activation_avg = tree.map(lambda w: hidden_avg @ w, weights_avg)
        return activation_avg
