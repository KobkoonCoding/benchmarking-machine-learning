# Details: tables, intervals, scope

All numbers come from `results/`; `docs/draw/render.py` fills them into this text. Square brackets are 95% intervals. Data, splits, baselines and measures: [PROTOCOL.md](PROTOCOL.md).

## The exchange rates

| part | method | rate | interval by |
|---|---|---|---|
| A | variational autoencoder | 2 latent variables = 13.4 [12.3 to 14.4] components of probabilistic PCA | test pictures and training runs |
| B | label spreading | 50 labels = 178 [165 to 191] labels (digits), 61 [59 to 64] (clothes), 27 [25 to 29] (photos) | draws of labels |
| C | physics-informed network | the equation = more than 64 readings in the forecast window (the largest number tried) for a network without the equation; 25 [16 to 46] for a method that assumes waves | springs |
| D | backpropagation | one gradient 3,686 [3,472 to 3,929] times cheaper than by differences | repeats |
| E | next-day direction from past prices | can pay 0.6 [-3.5 to 4.7] basis points of cost for each side: interval includes zero | blocks of 20 days |

**Size of the study.** 135,632 forecasts for 49 US industries, 100 random choices of labels on each of three picture sets, 300 simulated springs, 15 recordings of a real one, and 20 trained picture models tested on 10,000 pictures.

**Use.** Labels are expensive where experts must supply them, for example in [medical imaging](https://arxiv.org/abs/2303.12484), and many reported stock forecasts are [artefacts of the evaluation](https://arxiv.org/abs/2604.15531).

## A. Clothes from two numbers

![A map filled with real pictures of clothes. Bags, boots, sneakers, sandals, trousers, dresses, shirts and pullovers each have their own region.](images/a_map.png)

*Each real picture lies at the place that its two numbers give it.* [New clothes in a grid](images/a_clothes.png)

Fashion-MNIST. Autoencoder 784-512-256-64-2 and back, in NumPy, 120 passes, 5 training runs for each code size. All values on the 10,000 official test pictures.

| numbers in the code | log-likelihood, lower bound (nats) | equal to PCA components | by rebuilding error | names the kind of clothing | code numbers really used |
|---|---|---|---|---|---|
| 2 | 353.1 [342.8 to 362.6] | 13.4 [12.3 to 14.4] | 11.2 [10.6 to 11.9] | 74.5 [73.3 to 75.7]% | 2 to 2 |
| 5 | 507.4 [501.1 to 513.7] | 47.0 [45.7 to 48.1] | 31.8 [31.2 to 32.3] | 83.0 [82.3 to 83.7]% | 5 to 5 |
| 10 | 594.4 [587.5 to 601.1] | 93.1 [90.7 to 95.2] | 52.2 [51.5 to 52.9] | 85.0 [84.4 to 85.7]% | 10 to 10 |
| 20 | 633.9 [625.8 to 641.3] | 131.1 [125.9 to 135.8] | 65.6 [63.8 to 67.0] | 85.7 [85.1 to 86.3]% | 15 to 17 |

- **Noise model.** Gaussian pixels with one shared, learned variance for both models; grey levels get uniform noise, so the density is a lower bound on the probability of the real picture. A better decoder also lowers this variance, which changes the likelihood strongly. The rate by rebuilding error stands beside it because it does not depend on the variance.
- **How loose is the bound?** For two numbers the integral over the code can be computed nearly exactly. This was done for the first 1,000 test pictures. Some pictures determine their code to about a thousandth, so each peak is located first and then integrated in its own scale. The value lies 24.9 nats above the training bound, and with it two latent variables equal 16.7 [15.4 to 18.1] components. A wider search (ten starting points, a wider and finer grid) changes the mean by at most 0.67 nats.
- **Naming the kind** means 15 nearest neighbours on the code. From PCA codes: 54.2% with 2 numbers, 84.3% with 20; from all pixels 84.1%.
- **By kind, from two numbers.** Trousers are named rightly in 91% of cases, bags in 93%, but shirts in 35% and pullovers in 58%.
- **Check against theory.** A linear autoencoder ends 0.02 to 0.12 nats below the best value that is possible in theory ([fact 1](THEORY.md)).

## B. What unlabelled pictures are worth

![Three small line charts of the share recognised, by number of labels. Digits: far better with unlabelled pictures. Clothes: better at first, then slightly worse. Photos: worse.](images/b_labels.png)

*Higher is better. The black line is the best of three methods without unlabelled pictures.*

All settings come from MNIST; the chosen number of neighbours (5) and the settings of self-training lie at the edge of the tested grid, those of the labels-only classifiers inside it. The unlabelled pictures are scored. Each point is the mean over 100 random draws of the labels. "Labels only" is the best of three classifiers on the held-out pictures, which favours the baseline.

| set | links that join the same class | 10 labels | 50 labels | 100 labels | 500 labels | 50 labels are worth |
|---|---|---|---|---|---|---|
| digits, gain in points | 98% | 23.9 [22.9 to 25.0] | 9.7 [9.3 to 10.2] | 5.5 [5.2 to 5.8] | 1.2 [1.2 to 1.3] | 178 [165 to 191] |
| clothes | 78% | 8.3 [7.5 to 9.1] | 1.8 [1.4 to 2.2] | 0.3 [-0.1 to 0.6] | -1.2 [-1.4 to -1.1] | 61 [59 to 64] |
| photos (CIFAR-10 pixels) | 25% | -0.4 [-0.6 to -0.1] | -2.4 [-2.6 to -2.2] | -3.5 [-3.8 to -3.3] | -6.5 [-6.7 to -6.4] | 27 [25 to 29] |

Accuracy with 50 labels, in %:

| method | digits | clothes | photos |
|---|---|---|---|
| label spreading | 94.4 [94.1 to 94.8] | 65.7 [65.0 to 66.3] | 18.2 [17.9 to 18.5] |
| label propagation (Laplace learning) | 95.6 [95.2 to 96.0] | 60.1 [59.1 to 61.1] | 11.7 [11.4 to 12.1] |
| Poisson learning | 92.0 [91.2 to 92.8] | 59.1 [57.9 to 60.2] | 19.3 [19.0 to 19.6] |
| self-training | 86.9 [86.4 to 87.4] | 63.6 [62.9 to 64.2] | 19.6 [19.3 to 19.9] |
| labels only: logistic regression | 82.9 [82.4 to 83.3] | 63.8 [63.2 to 64.5] | 20.4 [20.1 to 20.6] |
| labels only: support vector machine | 84.7 [84.2 to 85.2] | 63.7 [63.0 to 64.4] | 20.6 [20.3 to 20.9] |
| labels only: nearest neighbour | 84.0 [83.5 to 84.5] | 58.7 [58.1 to 59.4] | 17.3 [17.1 to 17.6] |

- **Among the graph methods.** Label propagation is ahead of label spreading on digits at 50 labels, and Poisson learning is ahead with 10 labels on digits and clothes.
- **Published results reproduced.** On the graph published by Calder and others 2020 (built on learned features, not on pixels), our solvers give for 1 to 5 labels a class: Laplace 18.7, 31.6, 43.9, 52.3, 57.5 (published 18.4, 32.5, 44.0, 52.2, 57.9), Poisson 60.5, 65.4, 68.5, 70.3, 71.7 (published 60.8, 66.1, 69.6, 71.2, 72.4).
- **Controlled experiment, random links.** Digits, 50 labels. When links are replaced by random ones, the gain falls from 8.5 points to zero where 93% of links still join the same class.
- **Controlled experiment, unequal classes.** When half of the classes are ten times rarer among the unlabelled pictures, the gain goes from 8.5 [8.1 to 8.8] to 2.7 [2.2 to 3.2] points (mean over classes).
- **Choosing between the two from the labels at hand.** Cross-validation inside the labels picks the method. With 50 labels it is right in 100% (digits), 63% (clothes) and 69% (photos) of draws, and costs 0.0, 1.0 and 0.6 points against always knowing.

## C. What an equation is worth

![A damped swing. Measurements stop halfway. The network that knows the equation follows the true curve to the end; the one that knows only the measurements leaves it at once.](images/c_spring.png)

*In the blue area there are no measurements, only forecasts.*

100 held-out springs of each kind. 40 noisy readings over 4 swings, forecast over the next 4. The error is relative: 1 is the error of the constant forecast zero. Medians.

| truth | least squares | network with the equation | its constants, equation solved exactly | network without it |
|---|---|---|---|---|
| the equation is right | 0.073 [0.064 to 0.090] | 0.078 [0.065 to 0.095] | 0.074 [0.066 to 0.091] | 1.00 [1.00 to 1.00] |
| air drag grows with the square of the speed | 0.143 [0.129 to 0.159] | 0.147 [0.125 to 0.169] | 0.154 [0.138 to 0.174] | 1.00 [1.00 to 1.00] |
| dry friction | 0.121 [0.100 to 0.154] | 0.114 [0.099 to 0.142] | 0.117 [0.103 to 0.146] | 1.00 [1.00 to 1.00] |

- **Least squares against the network with the equation.** The ratio of their errors on the same spring has the median 0.924 [0.879 to 1.021] when the equation is right, 0.998 [0.970 to 1.028] with square drag and 1.009 [0.978 to 1.037] with dry friction. All three intervals include 1.
- **Readings replaced.** The network without the equation gets extra readings inside the forecast window and is tuned separately for that. When the equation is right, 0.125 is its error with 64 extra readings, still above the 0.078 of the network that has none and knows the equation. When the equation is slightly wrong, 18 [16 to 26] (square drag) and 24 [16 to 29] (dry friction) readings are enough.
- **Gaussian processes without the equation.** One assumes a smooth motion, the other a wave of unknown period whose shape may change slowly. The second is the strongest baseline without the equation. Median error for 0, 8, 16, 32 and 64 extra readings:

| truth | assumes a smooth motion | assumes a wave | network with the equation, no extra reading | readings the equation is worth against "a wave" |
|---|---|---|---|---|
| the equation is right | 0.99, 0.58, 0.21, 0.16, 0.11 | 0.41, 0.31, 0.10, 0.07, 0.05 | 0.078 | 25 [16 to 46] |
| square drag | 1.01, 0.55, 0.14, 0.10, 0.07 | 0.31, 0.23, 0.07, 0.05, 0.03 | 0.147 | 11 [10 to 12] |
| dry friction | 1.01, 0.52, 0.13, 0.08, 0.06 | 0.14, 0.08, 0.04, 0.03, 0.02 | 0.114 | 1 [0 to 2] |

The rate depends on the prior knowledge of the baseline and decreases when the equation is misspecified.
- **Two plain networks.** Tuned for forecasting, the network without the equation selects so strong a penalty that its forecast is practically zero: error 1.000. Tuned with readings in the forecast window, it fits the readings closely and leaves the truth when they stop; this network is the one in the picture, with an error of about 9 on the development springs.
- **The public study.** 200 noise draws of its setting. Typical error of the friction, network with equal weights over least squares: 1.002 [0.988 to 1.016]; of the stiffness 1.002 [0.990 to 1.014]. The median errors have the ratios 0.999 [0.936 to 1.078] and 0.994 [0.953 to 1.074]. All four intervals are centred near 1: over many draws the two methods are level. With a hundred times more weight on the equation the ratios are 1.000 [1.000 to 1.000] and 1.000 [1.000 to 1.000]: the network has become least squares, as [fact 3](THEORY.md) says. With a hundred times less they are 1.488 [1.247 to 1.814] and 1.457 [1.304 to 1.627].
- **Convergence check.** By fact 3 a network fit whose loss lies above that of least squares has not reached its minimum; it is restarted from new first guesses. After this check every fit passes.
- **Against the best possible.** No unbiased method can have a smaller spread than 0.362 for the friction and 7.33 for the stiffness (Cramér-Rao). Least squares has a typical error of 0.355 [0.317 to 0.392] and 7.80 [6.99 to 8.62]: it sits at the bound, within the accuracy of 200 draws.
- **Drift of the friction.** On average the network with equal weights is off by 0.038 [-0.011 to 0.088] (truth 4), least squares by 0.044 [-0.005 to 0.095].
- **A real spring.** 15 recordings of one spring, filmed by a phone ([M. P. Moreno de Souza](https://doi.org/10.5281/zenodo.23121777)). All are repeats of the same spring. Least squares forecasts better in 11. In two recordings the tracking was lost for a moment: in recording 15 during the learning part, where the height jumps from about 17 to 73 pixels, and in recording 14 during the forecast. In recording 15 least squares then finds a negative friction (error 3.54); the network cannot, because its constants are positive by construction. With friction kept from going below zero, least squares wins 12, its error in recording 15 falls to 0.92, and its median stays 0.127. Median error 0.127 against 0.135, and 1.00 without the equation. The phone app smooths its data: neighbouring errors are correlated (0.77; among the readings we used, every third one, 0.17). So no error bars from these recordings are given.

## D. A network by hand, and its loss surface

![A blue valley in three dimensions. An orange line runs from the high plain down into the valley.](images/d_surface.png)

*Height is the logarithm of the loss. The training stops on the slope of the valley floor, before the lowest point of this plane.*

Digits, 1,000 for training. Network 64-32-16-10 with 2,778 weights, momentum, 2,000 steps, ten training runs.

- **Equal to PyTorch.** After 500 steps from the same start the largest difference of any weight is 2e-15. 96.8% of new digits are read correctly.
- **Cost of a gradient.** Backpropagation gives all 2,778 slopes for the price of 1.5 [1.4 to 1.6] passes through the network. Central differences try each weight twice and need 5,556 passes (one-sided differences 2,779, with less accuracy), so they cost 3,686 [3,472 to 3,929] times as much (one core of a laptop). The whole gradient by differences, run once, took 3,502 times as long.
- **How the picture is made.** The plane holds the first two principal components of the path (Li and others 2018); the height is the logarithm of the loss on all training digits. The picture shows the first held-out run.

**What the picture suggests and what the full network shows:**

| what the picture suggests | measured on the full network |
|---|---|
| "The plane holds 98% of the path, so it shows the structure of the training." | A random walk of the same length: 76%. The same steps in random order, so with the same drift: 99%. A high share reflects drift. |
| "The end lies in a bowl." | 857 of 2778 directions still curve downwards. Of 10,000 random filter-normalised planes, 0.0% show one. A tenth of the way through the training, with steeper ways down, it is 0.0%. |
| "The path runs on this surface." | The path lies 3% higher than drawn at a typical point, because the drawn point is only its shadow in the plane. |

The downhill directions at the end are gentle: the steepest has curvature -0.00066, against 0.40 for the steepest upward one. Walking down the best of them lowers the loss from 0.00290 to 0.00285. The average curvature in a random plane follows from a formula ([fact 2](THEORY.md)): 0.2274 by the formula, 0.2284 measured.

## E. Direction of the next day

![Line chart from 2013 to 2023. One dollar in buy and hold becomes 3.59, with our forecasts 2.57, in the surest fifth 0.74.](images/e_money.png)

*"Our forecasts" holds everything that the model expects to rise tomorrow, "surest fifth" only the fifth with the highest probability.*

The 49 industry portfolios of the [Kenneth French library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 2,768 trading days from 2013 to 2023, 135,632 forecasts. Learned on the five years before each test year. A fair coin has 50%.

| | says "up" | accuracy, % | "always up", % | difference, points | gain in log loss over the base rate |
|---|---|---|---|---|---|
| 49 industries, our network | 89% | 52.4 [51.5 to 53.3] | 53.1 [52.1 to 54.2] | -0.77 [-1.23 to -0.38] | -0.00104 [-0.00200 to -0.00013] |
| 49 industries, boosted trees | 87% | 52.0 [51.1 to 53.0] | 53.1 [52.1 to 54.2] | -1.14 [-1.99 to -0.40] | -0.00229 [-0.00347 to -0.00109] |

Money, 5 basis points for each side, bought at the close that gives the signal. Buy and hold means equal shares at the start of a year and no trade until its end. The strategies restore equal shares every day; the small trades for that are not charged. Both conventions favour the strategies. The break-even cost is measured against equal shares every day, with the same average amount invested.

| | return a year | return for each unit of risk | one dollar becomes | money invested | break-even cost, basis points |
|---|---|---|---|---|---|
| buy and hold | 13.2% | 0.75 | 3.59 | 100% | |
| equal shares, restored every day | 13.1% | 0.73 | 3.52 | 100% | |
| our network: hold what should rise | 10.1% | 0.59 | 2.57 | 89% | 0.6 [-3.5 to 4.7] |
| our network: hold the fifth with the best chance | -0.9% | -0.05 | 0.74 | 100% | 1.1 [-0.0 to 2.4] |
| the same, by boosted trees | -6.4% | -0.34 | 0.41 | 100% | -0.2 [-1.3 to 0.8] |

- **Many industries, many tests.** Of the 98 pairs of industry and model none beats "always up" at the 5% level, even without a correction for multiple testing.

## Scope and conditions
- **Exchange rates** belong to these datasets, network sizes and noise levels. Other data give other rates; the measure stays the same.
- **A.** One set of pictures, 28 by 28, and a linear code as baseline. Two numbers keep the kind of trousers and bags and lose the difference between shirts, pullovers and coats.
- **B.** Distances between raw pixels. Label spreading gains where neighbours share a label: on digits at every number of labels, on clothes up to 50 labels, with a small loss from 200 labels on. On CIFAR-10 pixels it lowers the accuracy at every number of labels. Cross-validation inside the labels picks the better method in at least 99% of draws on digits, in 46 to 70% on clothes and in 69 to 100% on photos.
- **C.** Simulated springs with independent noise, and one real spring. Where the exact solution of the equation is known, direct least squares is as accurate as the network on simulated springs and more accurate in 11 of 15 recordings of the real one. Under dry friction, which the equation leaves out, its value against the wave model falls to 1 reading.
- **D.** A network of 2,778 weights, a size at which the whole Hessian can be computed.
- **E.** Past prices only, one country, two models. Model settings were selected on US single stocks, test years 2003 to 2012.
- **Evaluation.** Five elements were added or changed after the first evaluation on the held-out data. In part C: the Gaussian processes; two stronger penalties in the tuning of the network without the equation, on development springs; the restart of unconverged fits in the repetition of the public study; and the criterion for hypothesis C1, which now requires the whole interval to lie above 1. In part E: buy and hold now means equal shares at the start of each year and no trade until its end; the first evaluation used equal shares restored every day, which stays in the table. The rule that selects the stocks for choosing the settings of part E was also corrected, and the choice repeated on the years up to 2012. It returned the same settings, so the forecasts for the industries are unchanged.

## Hypotheses

| | Hypothesis | Result | Supported |
|---|---|---|---|
| A1 | A linear autoencoder reaches the optimum of probabilistic PCA to 0.5 nats | short by 0.02, 0.03, 0.02, 0.12 nats | yes |
| A2 | Two latent variables equal at least 10 components of probabilistic PCA | 13.4 [12.3, 14.4] by the training bound | yes |
| A3 | The kind of clothing is recognised from two numbers in under 75% of cases, from twenty in at least 80% | 74.5% and 85.7% | yes |
| B1 | Table 2 of Calder and others 2020 reproduced within 2 points | largest gap: Laplace 0.9, Poisson 1.1 points | yes |
| B2 | On digits, 50 labels with the unlabelled pictures are worth at least 100 labels | 178 [165, 191] labels | yes |
| B3 | On CIFAR-10 pixels label spreading is worse from 100 labels on | 100 labels: -3.5 points; 200 labels: -4.8 points; 500 labels: -6.5 points | yes |
| B4 | Cross-validation inside the labels picks the better method in at least 80% of draws, for each set and 50 labels or more | digits 50: 100%; digits 100: 99%; digits 200: 100%; digits 500: 99%; fashion 50: 63%; fashion 100: 46%; fashion 200: 66%; fashion 500: 70%; cifar 50: 69%; cifar 100: 75%; cifar 200: 88%; cifar 500: 100% | no |
| C1 | Over 200 noise draws of the public study least squares has the smaller typical error in both constants | network / least squares: friction 1.002 [0.988, 1.016], stiffness 1.002 [0.990, 1.014] | no |
| C2 | Without the equation the forecast is worse than zero motion; with it the error is at least 5 times smaller | error 1.00 without, 0.078 with; ratio 12.8 [10.5, 15.4] | no |
| C3 | With a misspecified equation least squares has the smaller median error, for both kinds of friction | square drag: 0.143 against 0.147; dry friction: 0.121 against 0.114 | no |
| C4 | On the real spring least squares forecasts better than the network in at least 10 of 15 recordings | 11 of 15 | yes |
| D1 | After 500 steps our weights equal PyTorch's to 1e-10 | largest difference 1.6e-15 | yes |
| D2 | The best plane shows less than 20 points more of the path than of a random walk (76%) | 98.0% against 76.0% | no |
| D3 | The Hessian has negative curvature at the end of training, and at least 90% of random planes show none | 857 of 2778 directions have negative curvature; 100.0% of planes show none | yes |
| E1 | Accuracy is not above "always up": upper limit of the difference below 1 point | -0.77 [-1.23, -0.38] points | yes |
| E2 | After costs the strategy earns less than buy and hold, also per unit of risk | 10.1% a year against 13.2%; per risk 0.59 against 0.75 | yes |

Two further hypotheses concern single stocks, whose prices are not distributed with this repository; they are not evaluated here.

## Tests
`pytest` checks each method against a library or a closed form. `tests/mutation.py` changes one line of the code at a time; the tests detect 24 of 24 changes.

## Code sources
- The network of part C starts from [harmonic-oscillator-pinn](https://github.com/benmoseley/harmonic-oscillator-pinn) by Ben Moseley (MIT); the head of [physics_net.py](../src/fiveideas/physics_net.py) lists the differences.
- Graph weights, Laplace learning and Poisson learning follow [GraphLearning](https://github.com/jwcalder/GraphLearning) by Jeff Calder (MIT) and are tested against it.
- Support vector machine, logistic regression and nearest neighbours: scikit-learn. Boosted trees: LightGBM. Automatic differentiation in part C: PyTorch.
