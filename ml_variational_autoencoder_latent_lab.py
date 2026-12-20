"""Variational autoencoder (VAE) implemented from scratch with the stdlib.

The encoder maps an 8-bit synthetic pattern to a Gaussian posterior
q(z|x) = N(mu, diag(exp(logvar))).  A latent vector is drawn with the
reparameterisation trick z = mu + sigma * epsilon, which keeps the
sampling step differentiable.  The decoder reconstructs the pattern with
a sigmoid output.  Training minimises

    ELBO loss = BCE reconstruction  +  beta * KL(q(z|x) || N(0, I))

using hand-derived gradients and plain SGD -- no NumPy, no autograd.
The demo trains on four prototype patterns, prints the loss curve,
shows where each pattern lands in latent space, reconstructs them, and
generates fresh patterns by sampling z from the prior N(0, I).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Vector = list[float]
Matrix = list[list[float]]


def sigmoid(value: float) -> float:
    """Numerically stable logistic sigmoid."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_v = math.exp(value)
    return exp_v / (1.0 + exp_v)


def matvec(matrix: Matrix, vector: Vector) -> Vector:
    """Return matrix @ vector for a small dense matrix."""
    return [sum(w * v for w, v in zip(row, vector)) for row in matrix]


def add(a: Vector, b: Vector) -> Vector:
    """Element-wise vector addition."""
    return [x + y for x, y in zip(a, b)]


def outer(a: Vector, b: Vector) -> Matrix:
    """Outer product a (x) b, used for weight gradients."""
    return [[x * y for y in b] for x in a]


def random_matrix(rows: int, cols: int, rng: random.Random,
                  scale: float) -> Matrix:
    """Small Gaussian-initialised weight matrix."""
    return [[rng.gauss(0.0, scale) for _ in range(cols)]
            for _ in range(rows)]


@dataclass
class ForwardCache:
    """Everything the backward pass needs from one forward pass."""
    x: Vector
    mu: Vector
    logvar: Vector
    epsilon: Vector
    z: Vector
    output: Vector


class VariationalAutoencoder:
    """Linear-encoder / linear-decoder VAE with manual backpropagation.

    A linear model is enough for the four well-separated prototype
    patterns used here and keeps every gradient easy to audit.
    """

    def __init__(self, input_dim: int, latent_dim: int, beta: float = 0.5,
                 seed: int = 7) -> None:
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.beta = beta
        self.rng = random.Random(seed)
        scale = 0.5
        self.w_mu = random_matrix(latent_dim, input_dim, self.rng, scale)
        self.b_mu: Vector = [0.0] * latent_dim
        self.w_logvar = random_matrix(latent_dim, input_dim, self.rng, 0.1)
        self.b_logvar: Vector = [-1.0] * latent_dim
        self.w_dec = random_matrix(input_dim, latent_dim, self.rng, scale)
        self.b_dec: Vector = [0.0] * input_dim

    def encode(self, x: Vector) -> tuple[Vector, Vector]:
        """Return (mu, logvar) of q(z|x); logvar is clamped for stability."""
        mu = add(matvec(self.w_mu, x), self.b_mu)
        raw = add(matvec(self.w_logvar, x), self.b_logvar)
        logvar = [max(-6.0, min(2.0, v)) for v in raw]
        return mu, logvar

    def reparameterise(self, mu: Vector, logvar: Vector,
                       epsilon: Vector | None = None) -> tuple[Vector, Vector]:
        """Sample z = mu + sigma * epsilon (the reparameterisation trick)."""
        if epsilon is None:
            epsilon = [self.rng.gauss(0.0, 1.0) for _ in mu]
        z = [m + math.exp(0.5 * lv) * e
             for m, lv, e in zip(mu, logvar, epsilon)]
        return z, epsilon

    def decode(self, z: Vector) -> Vector:
        """Map a latent vector back to per-bit probabilities."""
        return [sigmoid(v) for v in add(matvec(self.w_dec, z), self.b_dec)]

    def forward(self, x: Vector) -> ForwardCache:
        mu, logvar = self.encode(x)
        z, epsilon = self.reparameterise(mu, logvar)
        return ForwardCache(x, mu, logvar, epsilon, z, self.decode(z))

    @staticmethod
    def losses(cache: ForwardCache, beta: float) -> tuple[float, float, float]:
        """Return (total, reconstruction BCE, KL divergence)."""
        recon = 0.0
        for target, prob in zip(cache.x, cache.output):
            p = min(1.0 - 1e-9, max(1e-9, prob))
            recon -= target * math.log(p) + (1.0 - target) * math.log(1.0 - p)
        kl = -0.5 * sum(
            1.0 + lv - m * m - math.exp(lv)
            for m, lv in zip(cache.mu, cache.logvar)
        )
        return recon + beta * kl, recon, kl

    def train_step(self, x: Vector, lr: float) -> tuple[float, float, float]:
        """One SGD step on a single pattern; returns the three losses."""
        cache = self.forward(x)
        total, recon, kl = self.losses(cache, self.beta)

        # Decoder gradients: d(BCE)/d(logit) = output - target.
        d_logits = [o - t for o, t in zip(cache.output, cache.x)]
        grad_w_dec = outer(d_logits, cache.z)
        d_z = [sum(self.w_dec[i][j] * d_logits[i]
                   for i in range(self.input_dim))
               for j in range(self.latent_dim)]

        # Through z = mu + exp(logvar/2) * epsilon, plus the KL term.
        d_mu: Vector = []
        d_logvar: Vector = []
        for j in range(self.latent_dim):
            sigma = math.exp(0.5 * cache.logvar[j])
            d_mu.append(d_z[j] + self.beta * cache.mu[j])
            d_logvar.append(
                d_z[j] * 0.5 * sigma * cache.epsilon[j]
                + self.beta * 0.5 * (math.exp(cache.logvar[j]) - 1.0)
            )
        grad_w_mu = outer(d_mu, cache.x)
        grad_w_logvar = outer(d_logvar, cache.x)

        self._apply(self.w_dec, grad_w_dec, lr)
        self._apply(self.w_mu, grad_w_mu, lr)
        self._apply(self.w_logvar, grad_w_logvar, lr)
        self.b_dec = [b - lr * g for b, g in zip(self.b_dec, d_logits)]
        self.b_mu = [b - lr * g for b, g in zip(self.b_mu, d_mu)]
        self.b_logvar = [b - lr * g for b, g in zip(self.b_logvar, d_logvar)]
        return total, recon, kl

    @staticmethod
    def _apply(weights: Matrix, grads: Matrix, lr: float) -> None:
        for i, row in enumerate(weights):
            for j in range(len(row)):
                row[j] -= lr * grads[i][j]

    def generate(self, count: int) -> list[Vector]:
        """Sample z ~ N(0, I) from the prior and decode each sample."""
        samples = []
        for _ in range(count):
            z = [self.rng.gauss(0.0, 1.0) for _ in range(self.latent_dim)]
            samples.append(self.decode(z))
        return samples

    def reconstruct(self, x: Vector) -> Vector:
        """Deterministic reconstruction using the posterior mean mu."""
        mu, _ = self.encode(x)
        return self.decode(mu)


def make_patterns() -> dict[str, Vector]:
    """Four 8-bit prototype patterns the VAE must compress into 2-D."""
    return {
        "left-block":  [1, 1, 1, 1, 0, 0, 0, 0],
        "right-block": [0, 0, 0, 0, 1, 1, 1, 1],
        "alternating": [1, 0, 1, 0, 1, 0, 1, 0],
        "edges":       [1, 1, 0, 0, 0, 0, 1, 1],
    }


def noisy_copy(pattern: Vector, rng: random.Random,
               flip_prob: float = 0.05) -> Vector:
    """A training example: the prototype with occasional bit flips."""
    return [1.0 - bit if rng.random() < flip_prob else float(bit)
            for bit in pattern]


def format_bits(values: Vector) -> str:
    """Render probabilities as a compact bit string plus raw values."""
    bits = "".join("1" if v >= 0.5 else "0" for v in values)
    raw = " ".join(f"{v:.2f}" for v in values)
    return f"{bits}  [{raw}]"


def main() -> None:
    rng = random.Random(42)
    patterns = make_patterns()
    vae = VariationalAutoencoder(input_dim=8, latent_dim=2, beta=0.5, seed=7)

    print("=== Variational Autoencoder Latent Lab ===")
    print("input_dim=8  latent_dim=2  beta=0.5  optimiser=SGD(lr=0.05)")
    print("\nTraining on noisy copies of 4 prototype patterns...")
    names = list(patterns)
    epochs = 2500
    for epoch in range(1, epochs + 1):
        totals = [0.0, 0.0, 0.0]
        for _ in range(16):
            name = names[rng.randrange(len(names))]
            lr = 0.05 * (1.0 - 0.8 * epoch / epochs)  # decay for a stable finish
            losses = vae.train_step(noisy_copy(patterns[name], rng), lr=lr)
            for i in range(3):
                totals[i] += losses[i] / 16
        if epoch == 1 or epoch % 500 == 0:
            print(f"  epoch {epoch:5d}  total={totals[0]:.3f}  "
                  f"recon_BCE={totals[1]:.3f}  KL={totals[2]:.3f}")

    print("\nLatent posterior q(z|x) for each prototype:")
    for name, pattern in patterns.items():
        mu, logvar = vae.encode([float(b) for b in pattern])
        sigma = [math.exp(0.5 * lv) for lv in logvar]
        print(f"  {name:<12} mu=({mu[0]:+.2f}, {mu[1]:+.2f})  "
              f"sigma=({sigma[0]:.2f}, {sigma[1]:.2f})")

    print("\nReconstructions (decode of posterior mean):")
    for name, pattern in patterns.items():
        target = [float(b) for b in pattern]
        print(f"  {name:<12} target={format_bits(target)}")
        print(f"  {'':<12} recon ={format_bits(vae.reconstruct(target))}")

    print("\nGenerated samples z ~ N(0, I) decoded from the prior:")
    for i, sample in enumerate(vae.generate(6), start=1):
        print(f"  sample {i}: {format_bits(sample)}")

    print("\nLatent interpolation left-block -> right-block:")
    mu_a, _ = vae.encode([float(b) for b in patterns["left-block"]])
    mu_b, _ = vae.encode([float(b) for b in patterns["right-block"]])
    for step in range(6):
        t = step / 5
        z = [(1 - t) * a + t * b for a, b in zip(mu_a, mu_b)]
        print(f"  t={t:.1f}  z=({z[0]:+.2f}, {z[1]:+.2f})  "
              f"{format_bits(vae.decode(z))}")
    print("\nDone: smooth latent space => interpolation morphs one "
          "pattern into the other instead of jumping.")


if __name__ == "__main__":
    main()
