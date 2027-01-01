# Protocol

## Question
A method earns its place by what it replaces: data, labels, measurements or computation. For five classic methods we measure this quantity with one rule. **The exchange rate of a method is the amount of the plain resource that a strong baseline needs to reach the same result.**

| | Method | What it replaces | Closest work |
|---|---|---|---|
| A | variational autoencoder with a code of 2 numbers | dimensions of a linear code (probabilistic PCA) | [Lucas and others 2019](https://arxiv.org/abs/1911.02469) treat the linear case |
| B | label spreading | labels | [Calder and others 2020](https://arxiv.org/abs/2006.11184) compare graph methods with each other and with a nearest neighbour on learned features |
| C | physics-informed neural network | measurements in the forecast window | two public studies reach opposite conclusions about network and least squares: [one](https://github.com/cjcrowley/pinn-damped-oscillator) from a single noise draw, [one](https://github.com/NoveraNasa/physics-informed-system-identification) from three |
| D | backpropagation, and the picture of a loss surface | passes through the network | [Li and others 2018](https://arxiv.org/abs/1712.09913), [Antognini and Sohl-Dickstein 2018](https://arxiv.org/abs/1806.08805), [Böttcher and Wheeler 2022](https://arxiv.org/abs/2208.13219) |
| E | next-day direction from past prices | trading costs that the signal can pay | [an open study of one index](https://github.com/aydinmonavvari/ml-market-prediction-study) |

## Exchange rates
Between grid points the curve of the baseline is interpolated linearly (in log n for B and C). Where the baseline never arrives, the rate is reported as "more than" the largest amount tried.

| | Rate | Read from | 95% interval |
|---|---|---|---|
| A | K* = number of components k at which probabilistic PCA has the same mean held-out log-likelihood as the autoencoder | PCA curve, k = 1 to 200 | bootstrap over test pictures and 5 training runs |
| B | N*(n) = number of labels at which the best labels-only classifier reaches the accuracy of label spreading with n labels | labels-only curve, 10 to 1,000 labels | bootstrap over 100 label draws, paired |
| C | M* = number of extra readings *inside the forecast window* that a method without the equation needs to match the network that has the equation and no such reading | M = 0, 2, 4, ..., 64, same noise | bootstrap over 100 springs |
| D | R = time of one gradient by central differences (2P passes for P weights) / time of one gradient by backpropagation | timing and a count of multiplications | repeats |
| E | c* = cost for each side, in basis points, at which the strategy earns as much as equal shares with the same average amount invested: difference of mean daily gross returns / mean daily turnover | daily returns 2013 to 2023 | bootstrap over blocks of 20 days |

## Data and splits
Settings are selected on development data only and stored in `study/settings/`.

| | Development | Held out |
|---|---|---|
| A | 10,000 of the 60,000 training pictures of Fashion-MNIST | the 10,000 official test pictures; 5 training runs |
| B | MNIST, 10,000 pictures | digits (1,797), Fashion-MNIST (10,000 pictures of the training set), CIFAR-10 pixels (first training batch, 10,000); 10 to 500 labels, 100 random draws each |
| C | 40 simulated springs, seeds 0 to 39 | 100 springs, seeds 1000 to 1099, of three kinds: linear friction, drag that grows with the square of the speed, dry friction; 200 noise draws of the public study; 15 recordings of a real spring |
| D | digits, seeds 0 to 2 | digits, seeds 10 to 19 |
| E | US single stocks, test years 2003 to 2012 | 2013 to 2023: the 49 industry portfolios of the [Kenneth French library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), daily |

## Methods
**A.** One noise model for both sides: independent Gaussian pixels with one shared, learned variance. Grey levels v = 0 to 255 become (v + u)/256 with uniform u. The likelihood of PCA is exact. For the autoencoder three values are computed: the training bound, the importance-weighted bound and, for a code of two numbers, the integral over the code. The reported rate uses the training bound, the smallest of the three.

**B.** The unlabelled pictures themselves are scored, the same ones for every method. Settings of all methods come from MNIST, because they cannot be selected reliably from 10 labels ([Oliver and others 2018](https://arxiv.org/abs/1804.09170)). Two controlled experiments on digits with 50 labels vary the share of random links in the graph and the class balance among the unlabelled pictures.

**C.** Every method knows the readings and the form of the equation or none of it; constants and initial state are unknown. Readings cover 4 periods, the forecast the next 4. Error = root mean square of (forecast − truth) / root mean square of the truth over the forecast window; median over springs. The network with and without the equation is tuned on the same development springs.

**D.** The surface is drawn in the plane of the first two principal components of the training path, together with the share of the path that lies in this plane and the same share for a random walk of equal length. The Hessian of the network is computed exactly.

**E.** Signals use prices up to the close of day t and are traded at that close; cost 5 basis points for each side. Each model learns on the five years before its test year. Accuracy is compared with "always up" day by day.

## Baselines
- **A.** Probabilistic PCA with 1 to 200 components; autoencoders with codes of 5, 10 and 20 numbers.
- **B.** The best of three labels-only classifiers at each point (logistic regression, support vector machine, nearest neighbour); label propagation, Poisson learning, self-training.
- **C.** The same network without the equation; Gaussian processes that assume a smooth motion or a wave; least squares on the exact solution, with the Cramér-Rao bound as reference.
- **D.** PyTorch from the same start; central differences; a random walk; the exact Hessian.
- **E.** Always up; buy and hold; equal shares restored every day; boosted trees (LightGBM).

The hypotheses tested and their outcomes: [DETAILS.md](DETAILS.md#hypotheses).
