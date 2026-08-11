"""Reusable model architecture definitions for RNA structure models."""

import flax.linen as nn


class SimpleMLPLinear(nn.Module):
    """Simple MLP with linear matrix output."""

    features: list
    max_n: int

    @nn.compact
    def __call__(self, x):
        x = x.reshape((-1,))
        for feat in self.features:
            x = nn.Dense(feat)(x)
            x = nn.relu(x)
        x = nn.Dense(self.max_n * self.max_n)(x)
        return x.reshape((self.max_n, self.max_n))


class SimpleMLPTanh(nn.Module):
    """Simple MLP with tanh matrix output."""

    features: list
    max_n: int

    @nn.compact
    def __call__(self, x):
        x = x.reshape((-1,))
        for feat in self.features:
            x = nn.Dense(feat)(x)
            x = nn.relu(x)
        x = nn.Dense(self.max_n * self.max_n)(x)
        x = nn.tanh(x)
        return x.reshape((self.max_n, self.max_n))


class SimpleMLPSigmoid(nn.Module):
    """Simple MLP with sigmoid output over an (N, N) matrix."""

    features: list
    max_n: int
    output_kernel_std: float | None = None

    @nn.compact
    def __call__(self, x):
        x = x.reshape((-1,))
        for feat in self.features:
            x = nn.Dense(feat)(x)
            x = nn.relu(x)

        dense_kwargs = {}
        if self.output_kernel_std is not None:
            dense_kwargs["kernel_init"] = nn.initializers.normal(self.output_kernel_std)

        x = nn.Dense(self.max_n * self.max_n, **dense_kwargs)(x)
        x = nn.sigmoid(x)
        return x.reshape((self.max_n, self.max_n))


class SimpleMLPSigmoidSmallInit(SimpleMLPSigmoid):
    """Sigmoid MLP variant with small output-layer init used by legacy code."""

    output_kernel_std: float | None = 0.01
