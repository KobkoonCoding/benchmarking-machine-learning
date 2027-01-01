# What is an idea worth? 5 classics, measured

**Benchmarking machine learning** in Python with NumPy, SciPy and PyTorch: five classic methods, each measured by the data, labels or computation that it replaces.

![What is an idea worth? Five rows. 2 numbers per picture of clothes replace 13 components of PCA. 50 labels for digits replace 178 labels. One law of motion replaces 25 readings against a wave model. One run there and back replaces 5,556 runs forward. Old prices: no gain for the next day.](docs/images/main.png)

*Left: the resource used with the method. Right: what a strong baseline needs to reach the same result.*

By Kobkoon Janngam, mathematician and machine learning researcher, [kobkoon.optimizecoe.com](https://kobkoon.optimizecoe.com)

## Three numbers

- **50 labels do the work of 178** on handwritten digits, with label spreading over the unlabelled ones.
- **2 latent variables do the work of 13** principal components on pictures of clothes.
- **Every slope of a network 3,686 times faster** than by central differences, with weights equal to PyTorch's to 14 decimal places.

## What this project shows

- **Methods implemented from their equations:** [backpropagation and exact Hessian-vector products](src/fiveideas/net.py), a [variational autoencoder](src/fiveideas/vae.py), [label spreading with conjugate gradients](src/fiveideas/labels.py), [Levenberg-Marquardt for a physics-informed network](src/fiveideas/physics_net.py).
- **One measure for all of them:** the [exchange rate](docs/PROTOCOL.md#exchange-rates), with a 95% [bootstrap interval](src/fiveideas/stats.py) for every rate.
- **Strong baselines:** probabilistic PCA, support vector machines, Gaussian processes, least squares, boosted trees, buy and hold. [Published results are reproduced](docs/DETAILS.md#b-what-unlabelled-pictures-are-worth) to within 1.1 percentage points.
- **Theory beside the measurements:** [four facts](docs/THEORY.md), two of them with proof, each checked in the tests.
- **Tested code:** in [mutation testing](tests/mutation.py) the tests detect 24 of 24 changed lines.

## Try it

With Python 3.12 and a new environment:

```
git clone https://github.com/KobkoonCoding/benchmarking-machine-learning
cd benchmarking-machine-learning
pip install -r requirements.txt -e .
python examples/fifty_labels.py
```

After the installation this takes under a minute, without a graphics card. It names 1,747 digits from 50 labels and prints:

```
50 labels and the unlabelled digits: 94.3% right
50 labels alone:                     84.8% right
100 labels alone:                    90.3% right
200 labels alone:                    94.6% right
400 labels alone:                    97.4% right
```

![24 handwritten digits. Above each, the answer from labels only and the answer with the unlabelled digits. In 23 of the 24 the second one is right.](examples/fifty_labels.png)

*The first 24 digits on which the two answers differ. Blue is right, orange is wrong.*

With your own data, one row of numbers for each item and -1 for an unknown label:

```python
from fiveideas.labels import fill_in

names = fill_in(X, known)
```

[Inputs, settings and conditions](examples/README.md) · [the same example as a notebook](examples/fifty_labels.ipynb)

## The five methods

### 1. Squeeze clothes into 2 numbers

<img src="docs/images/card-1.png" width="440" alt="Card. Nine real pictures of clothing, the same rebuilt from two principal components, and by our autoencoder from two numbers. The kind of clothing is recognised in 54% against 74% of cases.">

A variational autoencoder encodes a picture $x$ of 784 pixels in two latent variables $z$. Training maximises the evidence lower bound:

```math
\log p(x) \ge \underbrace{\mathbb{E}_{q}\,\log p(x \mid z)}_{\text{reconstruction}} - \underbrace{\mathrm{KL}(q(z \mid x) \,\|\, p(z))}_{\text{distance to the prior}}
```

The pixel noise is Gaussian with one learned variance, so the bound can be compared with the exact likelihood of probabilistic PCA. PCA needs **13 components** to match our two variables on unseen pictures, and 93 to match ten. From the two numbers alone, a nearest-neighbour vote names the kind of clothing in 74% of cases; from two principal components in 54%.

### 2. Make 50 labels work like 178

<img src="docs/images/card-2.png" width="440" alt="Card. A map of 1,797 digits, 50 of them with a label. With labels only 15% are read wrongly, with the unlabelled digits 6%.">

Label spreading is semi-supervised learning on a graph: each digit is linked to its five nearest neighbours, and the votes $F$ are the fixed point of

```math
F \;=\; \underbrace{\alpha\, S F}_{\text{votes of the neighbours}} \;+\; \underbrace{(1-\alpha)\, Y}_{\text{known labels}}
```

with the normalised similarity matrix $S$, the known labels $Y$ and $\alpha = 0.95$. The eigenvalues of $S$ do not exceed 1, so the fixed point is unique; conjugate gradients find it for many label draws at once. The value of the unlabelled data follows the graph. On digits 98% of the links join the same class, and 50 labels do the work of **178**. On raw CIFAR-10 pixels it is 25%, and 50 labels do the work of 27.

### 3. Forecast a spring after the data stop

<img src="docs/images/card-3.png" width="440" alt="Card. A swinging spring, measured for four swings. A network without the law leaves the motion when the readings stop. The physics-informed network follows it with 8% error.">

A physics-informed neural network $u$ is fitted to the readings $y$ of a damped spring and to its equation of motion:

```math
\underbrace{\| y - u \|^2}_{\text{misfit to the readings}} \;+\; \underbrace{\lambda\, \| u'' + \mu u' + k u \|^2}_{\text{violation of the law}}
```

Friction $\mu$ and stiffness $k$ are unknown and learned with the network. The second term also holds where there are no readings, and it reduces the median forecast error over 100 springs from 1.00 to **0.078**. Without it, a network tuned for forecasting stays at zero, and one that fits the readings leaves the motion, as on the card. A Gaussian process that assumes a wave needs 25 extra readings in the forecast window to match it. As $\lambda$ grows, the network turns into least squares on the exact solution ([proof](docs/THEORY.md)); that direct fit reaches 0.073 here, and 0.127 against 0.135 on a real spring filmed by a phone.

### 4. Build a neural net by hand

<img src="docs/images/card-4.png" width="440" alt="Card. The loss of the network as a landscape of white lines. A blue line, the real path of the training, runs down into a valley.">

Backpropagation in NumPy, from two lines:

```math
\begin{aligned}
\delta_{l-1} &= (\delta_l W_l^\top) \odot \phi'(z_{l-1}) \\
\nabla W_l &= a_{l-1}^\top\, \delta_l
\end{aligned}
```

One backward run gives the slopes of all 2,778 weights for the cost of 1.5 forward runs; central differences need 5,556. The network reads 97% of new digits correctly. The card shows its loss in the plane of the first two principal components of the training path. The exact Hessian shows what such a picture leaves out: at the end of the training 857 directions still have negative curvature, and [none of 10,000 random planes contains one](docs/DETAILS.md#d-a-network-by-hand-and-its-loss-surface). A [formula for the mean curvature](docs/THEORY.md) in such planes explains why.

### 5. Predict tomorrow's market

<img src="docs/images/card-5.png" width="440" alt="Card. One dollar from 2013 to 2023: buy and hold $3.59, our forecasts $2.57, our surest fifth $0.74.">

A walk-forward test of market direction prediction: the network learns on five years of past prices, forecasts the next year day by day, and moves on. Skill is the mean difference between its hit rate $a_t$ and the hit rate $b_t$ of the constant forecast “up”:

```math
\Delta \;=\; \frac{1}{N} \sum_{t=1}^{N} (a_t - b_t)
```

Over 135,632 forecasts for 49 US industries the network is right in 52.4% of cases and “up” in 53.1%. With this model, past prices bring no gain for the next day. After costs of 5 basis points one dollar becomes 2.57 with the forecasts and 3.59 with buy and hold. This is not investment advice.

## Results

| Method | Does the work of (95% interval) | Part |
|---|---|---|
| 2 latent variables | **13.4 [12.3 to 14.4]** principal components | `a` |
| 50 labels, digits | **178 [165 to 191]** labels | `b` |
| 50 labels, clothes | 61 [59 to 64] labels | `b` |
| 50 labels, photos | 27 [25 to 29] labels | `b` |
| The law of the spring | **25 [16 to 46]** readings, against a wave model | `c` |
| The same law, spring with square drag | 11 [10 to 12] readings | `c` |
| The same law, spring with dry friction | 1 [0 to 2] readings | `c` |
| One gradient by backpropagation | 5,556 forward runs, **3,686 [3,472 to 3,929]** times faster | `d` |
| Past prices, next day | no gain: -0.77 [-1.23 to -0.38] points against “up” | `e` |

`python reproduce.py report` renews all tables and charts from the stored results in about two minutes, with a first download of 30 MB. A letter runs one part from the raw data, as in `python reproduce.py b`; this can take hours. [All results, charts and intervals](docs/DETAILS.md) · [protocol](docs/PROTOCOL.md)

## See it move

![Moving picture. A dot walks through a map made of small clothes. Beside it, the piece of clothing at that place changes from boot to bag to shirt to trousers.](docs/images/walk.gif)

*A walk through the latent plane of the autoencoder.*

## Scope

The exchange rates hold for these datasets, network sizes and noise levels; the way of measuring applies to any other. The pictures have 8 by 8 to 32 by 32 pixels, the springs are simulated except for one that was filmed, and part 5 covers US industry portfolios. [Scope and conditions](docs/DETAILS.md#scope-and-conditions)

## Built on

Methods: [variational autoencoder](https://arxiv.org/abs/1312.6114) (Kingma and Welling), [probabilistic PCA](https://doi.org/10.1111/1467-9868.00196) (Tipping and Bishop), [label spreading](https://papers.nips.cc/paper/2506-learning-with-local-and-global-consistency) (Zhou and others), [physics-informed networks](https://arxiv.org/abs/1711.10561) (Raissi and others), [loss surfaces](https://arxiv.org/abs/1712.09913) (Li and others).

Code: the spring network starts from [harmonic-oscillator-pinn](https://github.com/benmoseley/harmonic-oscillator-pinn) by B. Moseley (MIT) and uses PyTorch. The similarity graph follows [GraphLearning](https://github.com/jwcalder/GraphLearning) by J. Calder (MIT). The labels-only classifiers come from scikit-learn, the boosted trees from LightGBM.

Data: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) ([MIT](docs/licences/Fashion-MNIST-MIT.txt)), [handwritten digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) (Alpaydin and Kaynak, CC BY 4.0), MNIST, CIFAR-10, [a filmed spring](https://doi.org/10.5281/zenodo.23121777) (Moreno de Souza, CC BY 4.0), [Kenneth French's library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). [All sources](docs/REFERENCES.md)

```bibtex
@software{janngam2026idea,
  author = {Janngam, Kobkoon},
  title  = {What is an idea worth? 5 classics, measured},
  year   = {2026},
  url    = {https://github.com/KobkoonCoding/benchmarking-machine-learning}
}
```

Licence: [MIT](LICENSE)
