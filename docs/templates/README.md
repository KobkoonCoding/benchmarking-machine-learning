# What is an idea worth? 5 classics, measured

**Benchmarking machine learning** in Python with NumPy, SciPy and PyTorch: five classic methods, each measured by the data, labels or computation that it replaces.

![What is an idea worth? Five rows. 2 numbers per picture of clothes replace {{ round(a['autoencoder']['2']['straight_numbers_by_likelihood'][0]) }} components of PCA. 50 labels for digits replace {{ round(b['sets']['digits']['labels_replaced']['50'][0]) }} labels. One law of motion replaces {{ round(c['kinds']['right']['readings_replaced_against']['wave'][0]) }} readings against a wave model. One run there and back replaces {{ timing['passes_for_differences'] | ,d }} runs forward. Old prices: no gain for the next day.](docs/images/main.png)

*Left: the resource used with the method. Right: what a strong baseline needs to reach the same result.*

By Kobkoon Janngam, mathematician and machine learning researcher, [kobkoon.optimizecoe.com](https://kobkoon.optimizecoe.com)

## Three numbers

- **50 labels do the work of {{ round(b['sets']['digits']['labels_replaced']['50'][0]) }}** on handwritten digits, with label spreading over the unlabelled ones.
- **2 latent variables do the work of {{ round(a['autoencoder']['2']['straight_numbers_by_likelihood'][0]) }}** principal components on pictures of clothes.
- **Every slope of a network {{ timing['times_cheaper'][0] | ,.0f }} times faster** than by central differences, with weights equal to PyTorch's to 14 decimal places.

## What this project shows

- **Methods implemented from their equations:** [backpropagation and exact Hessian-vector products](src/fiveideas/net.py), a [variational autoencoder](src/fiveideas/vae.py), [label spreading with conjugate gradients](src/fiveideas/labels.py), [Levenberg-Marquardt for a physics-informed network](src/fiveideas/physics_net.py).
- **One measure for all of them:** the [exchange rate](docs/PROTOCOL.md#exchange-rates), with a 95% [bootstrap interval](src/fiveideas/stats.py) for every rate.
- **Strong baselines:** probabilistic PCA, support vector machines, Gaussian processes, least squares, boosted trees, buy and hold. [Published results are reproduced](docs/DETAILS.md#b-what-unlabelled-pictures-are-worth) to within {{ max(published['laplace']['largest_gap'], published['poisson']['largest_gap']) | .1f }} percentage points.
- **Theory beside the measurements:** [four facts](docs/THEORY.md), two of them with proof, each checked in the tests.
- **Tested code:** in [mutation testing](tests/mutation.py) the tests detect {{ mutation['detected'] }} of {{ mutation['mutants'] }} changed lines.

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

<img src="docs/images/card-1.png" width="440" alt="Card. Nine real pictures of clothing, the same rebuilt from two principal components, and by our autoencoder from two numbers. The kind of clothing is recognised in {{ 100 * a['straight']['kind_right']['2'] | .0f }}% against {{ 100 * a['autoencoder']['2']['kind_right'][0] | .0f }}% of cases.">

A variational autoencoder encodes a picture $x$ of 784 pixels in two latent variables $z$. Training maximises the evidence lower bound:

```math
\log p(x) \ge \underbrace{\mathbb{E}_{q}\,\log p(x \mid z)}_{\text{reconstruction}} - \underbrace{\mathrm{KL}(q(z \mid x) \,\|\, p(z))}_{\text{distance to the prior}}
```

The pixel noise is Gaussian with one learned variance, so the bound can be compared with the exact likelihood of probabilistic PCA. PCA needs **{{ round(a['autoencoder']['2']['straight_numbers_by_likelihood'][0]) }} components** to match our two variables on unseen pictures, and {{ round(a['autoencoder']['10']['straight_numbers_by_likelihood'][0]) }} to match ten. From the two numbers alone, a nearest-neighbour vote names the kind of clothing in {{ 100 * a['autoencoder']['2']['kind_right'][0] | .0f }}% of cases; from two principal components in {{ 100 * a['straight']['kind_right']['2'] | .0f }}%.

### 2. Make 50 labels work like {{ round(b['sets']['digits']['labels_replaced']['50'][0]) }}

<img src="docs/images/card-2.png" width="440" alt="Card. A map of 1,797 digits, 50 of them with a label. With labels only {{ 100 - 100 * b['sets']['digits']['accuracy']['kernel']['50'][0] | .0f }}% are read wrongly, with the unlabelled digits {{ 100 - 100 * b['sets']['digits']['accuracy']['spreading']['50'][0] | .0f }}%.">

Label spreading is semi-supervised learning on a graph: each digit is linked to its five nearest neighbours, and the votes $F$ are the fixed point of

```math
F \;=\; \underbrace{\alpha\, S F}_{\text{votes of the neighbours}} \;+\; \underbrace{(1-\alpha)\, Y}_{\text{known labels}}
```

with the normalised similarity matrix $S$, the known labels $Y$ and $\alpha = {{ b['settings']['spreading']['alpha'] }}$. The eigenvalues of $S$ do not exceed 1, so the fixed point is unique; conjugate gradients find it for many label draws at once. The value of the unlabelled data follows the graph. On digits {{ 100 * b['sets']['digits']['agreement'] | .0f }}% of the links join the same class, and 50 labels do the work of **{{ round(b['sets']['digits']['labels_replaced']['50'][0]) }}**. On raw CIFAR-10 pixels it is {{ 100 * b['sets']['cifar']['agreement'] | .0f }}%, and 50 labels do the work of {{ round(b['sets']['cifar']['labels_replaced']['50'][0]) }}.

### 3. Forecast a spring after the data stop

<img src="docs/images/card-3.png" width="440" alt="Card. A swinging spring, measured for four swings. A network without the law leaves the motion when the readings stop. The physics-informed network follows it with {{ 100 * picture_error['taught'] | .0f }}% error.">

A physics-informed neural network $u$ is fitted to the readings $y$ of a damped spring and to its equation of motion:

```math
\underbrace{\| y - u \|^2}_{\text{misfit to the readings}} \;+\; \underbrace{\lambda\, \| u'' + \mu u' + k u \|^2}_{\text{violation of the law}}
```

Friction $\mu$ and stiffness $k$ are unknown and learned with the network. The second term also holds where there are no readings, and it reduces the median forecast error over 100 springs from {{ c['kinds']['right']['median_error']['plain'][0] | .2f }} to **{{ c['kinds']['right']['median_error']['taught'][0] | .3f }}**. Without it, a network tuned for forecasting stays at zero, and one that fits the readings leaves the motion, as on the card. A Gaussian process that assumes a wave needs {{ round(c['kinds']['right']['readings_replaced_against']['wave'][0]) }} extra readings in the forecast window to match it. As $\lambda$ grows, the network turns into least squares on the exact solution ([proof](docs/THEORY.md)); that direct fit reaches {{ c['kinds']['right']['median_error']['least_squares'][0] | .3f }} here, and {{ c['real']['median_error']['least_squares'] | .3f }} against {{ c['real']['median_error']['taught'] | .3f }} on a real spring filmed by a phone.

### 4. Build a neural net by hand

<img src="docs/images/card-4.png" width="440" alt="Card. The loss of the network as a landscape of white lines. A blue line, the real path of the training, runs down into a valley.">

Backpropagation in NumPy, from two lines:

```math
\begin{aligned}
\delta_{l-1} &= (\delta_l W_l^\top) \odot \phi'(z_{l-1}) \\
\nabla W_l &= a_{l-1}^\top\, \delta_l
\end{aligned}
```

One backward run gives the slopes of all {{ timing['weights'] | ,d }} weights for the cost of {{ timing['gradient_costs_passes'][0] | .1f }} forward runs; central differences need {{ timing['passes_for_differences'] | ,d }}. The network reads {{ 100 * d['mean_and_interval']['test_accuracy'][0] | .0f }}% of new digits correctly. The card shows its loss in the plane of the first two principal components of the training path. The exact Hessian shows what such a picture leaves out: at the end of the training {{ d['mean_and_interval']['downhill_directions'][0] | .0f }} directions still have negative curvature, and [none of 10,000 random planes contains one](docs/DETAILS.md#d-a-network-by-hand-and-its-loss-surface). A [formula for the mean curvature](docs/THEORY.md) in such planes explains why.

### 5. Predict tomorrow's market

<img src="docs/images/card-5.png" width="440" alt="Card. One dollar from 2013 to 2023: buy and hold ${{ e[shown]['net']['money']['same_close']['buy_and_hold']['one_dollar_becomes'] | .2f }}, our forecasts ${{ e[shown]['net']['money']['same_close']['up']['after_costs']['one_dollar_becomes'] | .2f }}, our surest fifth ${{ e[shown]['net']['money']['same_close']['best']['after_costs']['one_dollar_becomes'] | .2f }}.">

A walk-forward test of market direction prediction: the network learns on five years of past prices, forecasts the next year day by day, and moves on. Skill is the mean difference between its hit rate $a_t$ and the hit rate $b_t$ of the constant forecast “up”:

```math
\Delta \;=\; \frac{1}{N} \sum_{t=1}^{N} (a_t - b_t)
```

Over {{ e[shown]['net']['guesses'] | ,d }} forecasts for 49 US industries the network is right in {{ 100 * e[shown]['net']['accuracy'][0] | .1f }}% of cases and “up” in {{ 100 * e[shown]['net']['always_up'][0] | .1f }}%. With this model, past prices bring no gain for the next day. After costs of 5 basis points one dollar becomes {{ e[shown]['net']['money']['same_close']['up']['after_costs']['one_dollar_becomes'] | .2f }} with the forecasts and {{ e[shown]['net']['money']['same_close']['buy_and_hold']['one_dollar_becomes'] | .2f }} with buy and hold. This is not investment advice.

## Results

| Method | Does the work of (95% interval) | Part |
|---|---|---|
| 2 latent variables | **{{ ci(a['autoencoder']['2']['straight_numbers_by_likelihood']) | .1f }}** principal components | `a` |
| 50 labels, digits | **{{ ci(b['sets']['digits']['labels_replaced']['50']) | .0f }}** labels | `b` |
| 50 labels, clothes | {{ ci(b['sets']['fashion']['labels_replaced']['50']) | .0f }} labels | `b` |
| 50 labels, photos | {{ ci(b['sets']['cifar']['labels_replaced']['50']) | .0f }} labels | `b` |
| The law of the spring | **{{ ci(c['kinds']['right']['readings_replaced_against']['wave']) | .0f }}** readings, against a wave model | `c` |
| The same law, spring with square drag | {{ ci(c['kinds']['square']['readings_replaced_against']['wave']) | .0f }} readings | `c` |
| The same law, spring with dry friction | {{ ci(c['kinds']['dry']['readings_replaced_against']['wave']) | .0f }} readings | `c` |
| One gradient by backpropagation | {{ timing['passes_for_differences'] | ,d }} forward runs, **{{ ci(timing['times_cheaper']) | ,.0f }}** times faster | `d` |
| Past prices, next day | no gain: {{ ci(e[shown]['net']['better_than_always_up'], 100) | .2f }} points against “up” | `e` |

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
