import flax.linen as nn


class MLP(nn.Module):
    """Vanilla neural network with layer norm and relu activations."""

    hidden_units: list[int]

    # Whether to add a bias to the output (last layer).
    use_bias: bool = True

    # In flow networks, the output of the conditioner network in an affine
    # transformation is exponentiated to scale the variables. That is,
    #
    #  z -> x = exp[a] z + b.
    #
    # To prevent exponential growth when applying multiple affine transformation in
    # sequence, we use norm-preserving weight initialization: orthogonal kernel.
    kernel_init: callable = nn.initializers.orthogonal()

    @nn.compact
    def __call__(self, x):
        layers = []
        for layer_size in self.hidden_units[:-1]:
            layers.extend([nn.Dense(layer_size, kernel_init=self.kernel_init), nn.relu])
        # Initialise weights and biases of final layer to zero -> identity function.
        layers.append(
            nn.Dense(
                self.hidden_units[-1],
                use_bias=self.use_bias,
                kernel_init=self.kernel_init,
                bias_init=nn.initializers.zeros,
            )
        )
        neural_net = nn.Sequential(layers)
        return neural_net(x)
