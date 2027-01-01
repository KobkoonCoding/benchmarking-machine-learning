# Four facts the study uses

Two are proved here, one is classical and cited, one is a published formula. Each is also checked in the tests.

## 1. A linear autoencoder can at best reach probabilistic PCA (part A)
*Cited:* [Lucas and others 2019](https://arxiv.org/abs/1911.02469); [Tipping and Bishop 1999](https://doi.org/10.1111/1467-9868.00196).
If encoder and decoder are linear and all pixels share one noise variance, the best value of the training bound is the exact maximum likelihood of probabilistic PCA.
This gives the training code a target known in advance; it ends 0.02 to 0.12 nats below it ([result](../results/a_straight.json)).
[The test](../tests/test_vae.py) writes the optimal weights down without training. There the bound is tight, the importance-weighted bound has no error at all, and the gradient is zero.

## 2. The average curvature seen in a random filter-normalised direction (part D)
Let θ be the weights, H the Hessian of the loss at θ, and let the incoming weights of neuron f be the block θ_f with n_f numbers. A filter-normalised direction (Li and others 2018)
has blocks d_f = |θ_f| u_f, where the u_f are independent and uniform on the unit sphere. Biases stay fixed.

**Statement.** E[d'Hd] = Σ_f |θ_f|² tr(H_ff) / n_f.

**Proof.** Write d'Hd = Σ_f Σ_g d_f' H_fg d_g. For f ≠ g the blocks are independent with mean zero, so E[d_f' H_fg d_g] = 0. For f = g, the uniform law on the sphere is unchanged by rotations,
so E[u_f u_f'] is a multiple of the identity with trace 1, that is I/n_f. Hence E[d_f' H_ff d_f] = |θ_f|² tr(H_ff)/n_f. ∎

**What it means.** The picture shows a weighted *mean* of all curvatures. A few steep upward directions hide hundreds of gentle downward ones. This carries the result of
[Böttcher and Wheeler](https://arxiv.org/abs/2208.13219) for plain Gaussian directions over to filter-normalised ones.

## 3. A network with a heavily weighted equation becomes least squares (part C)
Let u be any curve the network can draw, D(u) ≥ 0 its misfit to the readings and R(u) ≥ 0 its mean squared violation of the equation (constants included in u). The network minimises D + λR.

**Assumption.** The network can draw the least-squares curve u*, the exact solution of the equation with the smallest misfit. (A finite network can do so only approximately; then the statement holds up to that error.)

**Statement.** Every minimiser u_λ satisfies D(u_λ) ≤ D(u*) and R(u_λ) ≤ D(u*)/λ.

**Proof.** R(u*) = 0, so D(u_λ) + λR(u_λ) ≤ D(u*) + λ·0. Both terms on the left are nonnegative. ∎

**What it means.** The trained network always fits the readings at least as closely as least squares does, noise included. Its freedom to do so shrinks like 1/λ. In the limit λ → ∞ only exact solutions with
the smallest misfit remain, which is least squares. At a finite weight the network is a different method, compared with least squares in [part C](DETAILS.md#c-what-an-equation-is-worth).

## 4. The principal components of a random walk (part D)
*Cited:* [Antognini and Sohl-Dickstein 2018](https://arxiv.org/abs/1806.08805), equation 12. For a long random walk in many dimensions, component k of a principal component analysis holds the share 6/(π²k²) of the variance.
Two components hold 76%. [The test](../tests/test_surface.py) reproduces it.
