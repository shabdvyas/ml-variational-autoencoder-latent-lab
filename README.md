# Ml Variational Autoencoder Latent Lab

![Python](https://img.shields.io/badge/Python-3.x-blue)

A variational autoencoder built from scratch: Gaussian encoder (mu/logvar), reparameterisation trick, KL + reconstruction loss, and prior sampling on synthetic 8-bit patterns.

## Features

- Encoder producing mu and logvar for q(z|x), with clamped log-variance for stability
- Reparameterisation trick z = mu + sigma * epsilon keeping sampling differentiable
- Hand-derived backpropagation for BCE reconstruction + beta-weighted KL divergence
- Latent-space inspection, deterministic reconstruction, and prior generation
- Latent interpolation demo morphing one pattern into another

## How to run

```bash
python3 ml_variational_autoencoder_latent_lab.py
```

## Author

Shabd Vyas — AI Engineer

Website: https://shabdvyas.in

LinkedIn: https://www.linkedin.com/in/shabdvyas
