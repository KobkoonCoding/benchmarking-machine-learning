# Details: tables, intervals, scope

All numbers come from `results/`; `docs/draw/render.py` fills them into this text. Square brackets are 95% intervals. Data, splits, baselines and measures: [PROTOCOL.md](PROTOCOL.md).

## The exchange rates

| part | method | rate | interval by |
|---|---|---|---|
| A | variational autoencoder | 2 latent variables = {{ ci(a['autoencoder']['2']['straight_numbers_by_likelihood']) | .1f }} components of probabilistic PCA | test pictures and training runs |
| B | label spreading | 50 labels = {{ ci(b['sets']['digits']['labels_replaced']['50']) | .0f }} labels (digits), {{ ci(b['sets']['fashion']['labels_replaced']['50']) | .0f }} (clothes), {{ ci(b['sets']['cifar']['labels_replaced']['50']) | .0f }} (photos) | draws of labels |
| C | physics-informed network | the equation = {{ least(c['kinds']['right']['readings_replaced'], '64') }} readings in the forecast window (the largest number tried) for a network without the equation; {{ ci(c['kinds']['right']['readings_replaced_against']['wave']) | .0f }} for a method that assumes waves | springs |
| D | backpropagation | one gradient {{ ci(timing['times_cheaper']) | ,.0f }} times cheaper than by differences | repeats |
| E | next-day direction from past prices | can pay {{ ci(e[shown]['net']['money']['same_close']['up']['even_cost_basis_points']) | .1f }} basis points of cost for each side: interval includes zero | blocks of 20 days |

**Size of the study.** {{ e[shown]['net']['guesses'] | ,d }} forecasts for 49 US industries, 100 random choices of labels on each of three picture sets, 300 simulated springs, {{ c['real']['recordings'] }} recordings of a real one, and 20 trained picture models tested on 10,000 pictures.

**Use.** Labels are expensive where experts must supply them, for example in [medical imaging](https://arxiv.org/abs/2303.12484), and many reported stock forecasts are [artefacts of the evaluation](https://arxiv.org/abs/2604.15531).

## A. Clothes from two numbers

![A map filled with real pictures of clothes. Bags, boots, sneakers, sandals, trousers, dresses, shirts and pullovers each have their own region.](images/a_map.png)

*Each real picture lies at the place that its two numbers give it.* [New clothes in a grid](images/a_clothes.png)

Fashion-MNIST. Autoencoder 784-512-256-64-2 and back, in NumPy, {{ a['settings']['epochs'] }} passes, {{ a['settings']['seeds'] }} training runs for each code size. All values on the 10,000 official test pictures.

| numbers in the code | log-likelihood, lower bound (nats) | equal to PCA components | by rebuilding error | names the kind of clothing | code numbers really used |
|---|---|---|---|---|---|
| 2 | {{ ci(a['autoencoder']['2']['bound']) | .1f }} | {{ ci(a['autoencoder']['2']['straight_numbers_by_likelihood']) | .1f }} | {{ ci(a['autoencoder']['2']['straight_numbers_by_error']) | .1f }} | {{ ci(a['autoencoder']['2']['kind_right'], 100) | .1f }}% | {{ min(a['autoencoder']['2']['numbers_used']) }} to {{ max(a['autoencoder']['2']['numbers_used']) }} |
| 5 | {{ ci(a['autoencoder']['5']['bound']) | .1f }} | {{ ci(a['autoencoder']['5']['straight_numbers_by_likelihood']) | .1f }} | {{ ci(a['autoencoder']['5']['straight_numbers_by_error']) | .1f }} | {{ ci(a['autoencoder']['5']['kind_right'], 100) | .1f }}% | {{ min(a['autoencoder']['5']['numbers_used']) }} to {{ max(a['autoencoder']['5']['numbers_used']) }} |
| 10 | {{ ci(a['autoencoder']['10']['bound']) | .1f }} | {{ ci(a['autoencoder']['10']['straight_numbers_by_likelihood']) | .1f }} | {{ ci(a['autoencoder']['10']['straight_numbers_by_error']) | .1f }} | {{ ci(a['autoencoder']['10']['kind_right'], 100) | .1f }}% | {{ min(a['autoencoder']['10']['numbers_used']) }} to {{ max(a['autoencoder']['10']['numbers_used']) }} |
| 20 | {{ ci(a['autoencoder']['20']['bound']) | .1f }} | {{ ci(a['autoencoder']['20']['straight_numbers_by_likelihood']) | .1f }} | {{ ci(a['autoencoder']['20']['straight_numbers_by_error']) | .1f }} | {{ ci(a['autoencoder']['20']['kind_right'], 100) | .1f }}% | {{ min(a['autoencoder']['20']['numbers_used']) }} to {{ max(a['autoencoder']['20']['numbers_used']) }} |

- **Noise model.** Gaussian pixels with one shared, learned variance for both models; grey levels get uniform noise, so the density is a lower bound on the probability of the real picture. A better decoder also lowers this variance, which changes the likelihood strongly. The rate by rebuilding error stands beside it because it does not depend on the variance.
- **How loose is the bound?** For two numbers the integral over the code can be computed nearly exactly. This was done for the first 1,000 test pictures. Some pictures determine their code to about a thousandth, so each peak is located first and then integrated in its own scale. The value lies {{ a['autoencoder']['2']['integral_minus_bound'] | .1f }} nats above the training bound, and with it two latent variables equal {{ ci(a['autoencoder']['2']['straight_numbers_by_integral']) | .1f }} components. A wider search (ten starting points, a wider and finer grid) changes the mean by at most {{ a['autoencoder']['2']['finer_search_changes_the_mean_by'] | .2f }} nats.
- **Naming the kind** means 15 nearest neighbours on the code. From PCA codes: {{ 100 * a['straight']['kind_right']['2'] | .1f }}% with 2 numbers, {{ 100 * a['straight']['kind_right']['20'] | .1f }}% with 20; from all pixels {{ 100 * a['straight']['kind_right_from_pixels'] | .1f }}%.
- **By kind, from two numbers.** Trousers are named rightly in {{ 100 * a['autoencoder']['2']['kind_right_by_class']['trousers'] | .0f }}% of cases, bags in {{ 100 * a['autoencoder']['2']['kind_right_by_class']['bag'] | .0f }}%, but shirts in {{ 100 * a['autoencoder']['2']['kind_right_by_class']['shirt'] | .0f }}% and pullovers in {{ 100 * a['autoencoder']['2']['kind_right_by_class']['pullover'] | .0f }}%.
- **Check against theory.** A linear autoencoder ends {{ min(r['short_by'] for r in straight) | .2f }} to {{ max(r['short_by'] for r in straight) | .2f }} nats below the best value that is possible in theory ([fact 1](THEORY.md)).

## B. What unlabelled pictures are worth

![Three small line charts of the share recognised, by number of labels. Digits: far better with unlabelled pictures. Clothes: better at first, then slightly worse. Photos: worse.](images/b_labels.png)

*Higher is better. The black line is the best of three methods without unlabelled pictures.*

All settings come from MNIST; the chosen number of neighbours (5) and the settings of self-training lie at the edge of the tested grid, those of the labels-only classifiers inside it. The unlabelled pictures are scored. Each point is the mean over 100 random draws of the labels. "Labels only" is the best of three classifiers on the held-out pictures, which favours the baseline.

| set | links that join the same class | 10 labels | 50 labels | 100 labels | 500 labels | 50 labels are worth |
|---|---|---|---|---|---|---|
| digits, gain in points | {{ 100 * b['sets']['digits']['agreement'] | .0f }}% | {{ ci(b['sets']['digits']['gain']['10'], 100) | .1f }} | {{ ci(b['sets']['digits']['gain']['50'], 100) | .1f }} | {{ ci(b['sets']['digits']['gain']['100'], 100) | .1f }} | {{ ci(b['sets']['digits']['gain']['500'], 100) | .1f }} | {{ ci(b['sets']['digits']['labels_replaced']['50']) | .0f }} |
| clothes | {{ 100 * b['sets']['fashion']['agreement'] | .0f }}% | {{ ci(b['sets']['fashion']['gain']['10'], 100) | .1f }} | {{ ci(b['sets']['fashion']['gain']['50'], 100) | .1f }} | {{ ci(b['sets']['fashion']['gain']['100'], 100) | .1f }} | {{ ci(b['sets']['fashion']['gain']['500'], 100) | .1f }} | {{ ci(b['sets']['fashion']['labels_replaced']['50']) | .0f }} |
| photos (CIFAR-10 pixels) | {{ 100 * b['sets']['cifar']['agreement'] | .0f }}% | {{ ci(b['sets']['cifar']['gain']['10'], 100) | .1f }} | {{ ci(b['sets']['cifar']['gain']['50'], 100) | .1f }} | {{ ci(b['sets']['cifar']['gain']['100'], 100) | .1f }} | {{ ci(b['sets']['cifar']['gain']['500'], 100) | .1f }} | {{ ci(b['sets']['cifar']['labels_replaced']['50']) | .0f }} |

Accuracy with 50 labels, in %:

| method | digits | clothes | photos |
|---|---|---|---|
| label spreading | {{ ci(b['sets']['digits']['accuracy']['spreading']['50'], 100) | .1f }} | {{ ci(b['sets']['fashion']['accuracy']['spreading']['50'], 100) | .1f }} | {{ ci(b['sets']['cifar']['accuracy']['spreading']['50'], 100) | .1f }} |
| label propagation (Laplace learning) | {{ ci(b['sets']['digits']['accuracy']['laplace']['50'], 100) | .1f }} | {{ ci(b['sets']['fashion']['accuracy']['laplace']['50'], 100) | .1f }} | {{ ci(b['sets']['cifar']['accuracy']['laplace']['50'], 100) | .1f }} |
| Poisson learning | {{ ci(b['sets']['digits']['accuracy']['poisson']['50'], 100) | .1f }} | {{ ci(b['sets']['fashion']['accuracy']['poisson']['50'], 100) | .1f }} | {{ ci(b['sets']['cifar']['accuracy']['poisson']['50'], 100) | .1f }} |
| self-training | {{ ci(b['sets']['digits']['accuracy']['self']['50'], 100) | .1f }} | {{ ci(b['sets']['fashion']['accuracy']['self']['50'], 100) | .1f }} | {{ ci(b['sets']['cifar']['accuracy']['self']['50'], 100) | .1f }} |
| labels only: logistic regression | {{ ci(b['sets']['digits']['accuracy']['logistic']['50'], 100) | .1f }} | {{ ci(b['sets']['fashion']['accuracy']['logistic']['50'], 100) | .1f }} | {{ ci(b['sets']['cifar']['accuracy']['logistic']['50'], 100) | .1f }} |
| labels only: support vector machine | {{ ci(b['sets']['digits']['accuracy']['kernel']['50'], 100) | .1f }} | {{ ci(b['sets']['fashion']['accuracy']['kernel']['50'], 100) | .1f }} | {{ ci(b['sets']['cifar']['accuracy']['kernel']['50'], 100) | .1f }} |
| labels only: nearest neighbour | {{ ci(b['sets']['digits']['accuracy']['nearest']['50'], 100) | .1f }} | {{ ci(b['sets']['fashion']['accuracy']['nearest']['50'], 100) | .1f }} | {{ ci(b['sets']['cifar']['accuracy']['nearest']['50'], 100) | .1f }} |

- **Among the graph methods.** Label propagation is ahead of label spreading on digits at 50 labels, and Poisson learning is ahead with 10 labels on digits and clothes.
- **Published results reproduced.** On the graph published by Calder and others 2020 (built on learned features, not on pixels), our solvers give for 1 to 5 labels a class: Laplace {{ ', '.join(format(v, '.1f') for v in published['laplace']['ours']) }} (published {{ ', '.join(format(v, '.1f') for v in published['laplace']['published']) }}), Poisson {{ ', '.join(format(v, '.1f') for v in published['poisson']['ours']) }} (published {{ ', '.join(format(v, '.1f') for v in published['poisson']['published']) }}).
- **Controlled experiment, random links.** Digits, 50 labels. When links are replaced by random ones, the gain falls from {{ 100 * b['harm']['wrong_links'][0]['gain'][0] | .1f }} points to zero where {{ 100 * b['harm']['agreement_where_gain_is_zero'] | .0f }}% of links still join the same class.
- **Controlled experiment, unequal classes.** When half of the classes are ten times rarer among the unlabelled pictures, the gain goes from {{ ci(b['harm']['unequal'][0]['gain'], 100) | .1f }} to {{ ci(b['harm']['unequal'][-1]['gain'], 100) | .1f }} points (mean over classes).
- **Choosing between the two from the labels at hand.** Cross-validation inside the labels picks the method. With 50 labels it is right in {{ 100 * b['sets']['digits']['rule']['50']['right_side'][0] | .0f }}% (digits), {{ 100 * b['sets']['fashion']['rule']['50']['right_side'][0] | .0f }}% (clothes) and {{ 100 * b['sets']['cifar']['rule']['50']['right_side'][0] | .0f }}% (photos) of draws, and costs {{ 100 * b['sets']['digits']['rule']['50']['accuracy_lost'] | .1f }}, {{ 100 * b['sets']['fashion']['rule']['50']['accuracy_lost'] | .1f }} and {{ 100 * b['sets']['cifar']['rule']['50']['accuracy_lost'] | .1f }} points against always knowing.

## C. What an equation is worth

![A damped swing. Measurements stop halfway. The network that knows the equation follows the true curve to the end; the one that knows only the measurements leaves it at once.](images/c_spring.png)

*In the blue area there are no measurements, only forecasts.*

100 held-out springs of each kind. 40 noisy readings over 4 swings, forecast over the next 4. The error is relative: 1 is the error of the constant forecast zero. Medians.

| truth | least squares | network with the equation | its constants, equation solved exactly | network without it |
|---|---|---|---|---|
| the equation is right | {{ ci(c['kinds']['right']['median_error']['least_squares']) | .3f }} | {{ ci(c['kinds']['right']['median_error']['taught']) | .3f }} | {{ ci(c['kinds']['right']['median_error']['taught_constants_solved']) | .3f }} | {{ ci(c['kinds']['right']['median_error']['plain']) | .2f }} |
| air drag grows with the square of the speed | {{ ci(c['kinds']['square']['median_error']['least_squares']) | .3f }} | {{ ci(c['kinds']['square']['median_error']['taught']) | .3f }} | {{ ci(c['kinds']['square']['median_error']['taught_constants_solved']) | .3f }} | {{ ci(c['kinds']['square']['median_error']['plain']) | .2f }} |
| dry friction | {{ ci(c['kinds']['dry']['median_error']['least_squares']) | .3f }} | {{ ci(c['kinds']['dry']['median_error']['taught']) | .3f }} | {{ ci(c['kinds']['dry']['median_error']['taught_constants_solved']) | .3f }} | {{ ci(c['kinds']['dry']['median_error']['plain']) | .2f }} |

- **Least squares against the network with the equation.** The ratio of their errors on the same spring has the median {{ ci(c['kinds']['right']['least_squares_over_taught']['median_ratio']) | .3f }} when the equation is right, {{ ci(c['kinds']['square']['least_squares_over_taught']['median_ratio']) | .3f }} with square drag and {{ ci(c['kinds']['dry']['least_squares_over_taught']['median_ratio']) | .3f }} with dry friction. All three intervals include 1.
- **Readings replaced.** The network without the equation gets extra readings inside the forecast window and is tuned separately for that. When the equation is right, {{ c['kinds']['right']['plain_with_readings_ahead']['64'][0] | .3f }} is its error with 64 extra readings, still above the {{ c['kinds']['right']['median_error']['taught'][0] | .3f }} of the network that has none and knows the equation. When the equation is slightly wrong, {{ ci(c['kinds']['square']['readings_replaced']) | .0f }} (square drag) and {{ ci(c['kinds']['dry']['readings_replaced']) | .0f }} (dry friction) readings are enough.
- **Gaussian processes without the equation.** One assumes a smooth motion, the other a wave of unknown period whose shape may change slowly. The second is the strongest baseline without the equation. Median error for 0, 8, 16, 32 and 64 extra readings:

| truth | assumes a smooth motion | assumes a wave | network with the equation, no extra reading | readings the equation is worth against "a wave" |
|---|---|---|---|---|
| the equation is right | {{ c['kinds']['right']['error_without_equation']['smooth']['0'][0] | .2f }}, {{ c['kinds']['right']['error_without_equation']['smooth']['8'][0] | .2f }}, {{ c['kinds']['right']['error_without_equation']['smooth']['16'][0] | .2f }}, {{ c['kinds']['right']['error_without_equation']['smooth']['32'][0] | .2f }}, {{ c['kinds']['right']['error_without_equation']['smooth']['64'][0] | .2f }} | {{ c['kinds']['right']['error_without_equation']['wave']['0'][0] | .2f }}, {{ c['kinds']['right']['error_without_equation']['wave']['8'][0] | .2f }}, {{ c['kinds']['right']['error_without_equation']['wave']['16'][0] | .2f }}, {{ c['kinds']['right']['error_without_equation']['wave']['32'][0] | .2f }}, {{ c['kinds']['right']['error_without_equation']['wave']['64'][0] | .2f }} | {{ c['kinds']['right']['median_error']['taught'][0] | .3f }} | {{ ci(c['kinds']['right']['readings_replaced_against']['wave']) | .0f }} |
| square drag | {{ c['kinds']['square']['error_without_equation']['smooth']['0'][0] | .2f }}, {{ c['kinds']['square']['error_without_equation']['smooth']['8'][0] | .2f }}, {{ c['kinds']['square']['error_without_equation']['smooth']['16'][0] | .2f }}, {{ c['kinds']['square']['error_without_equation']['smooth']['32'][0] | .2f }}, {{ c['kinds']['square']['error_without_equation']['smooth']['64'][0] | .2f }} | {{ c['kinds']['square']['error_without_equation']['wave']['0'][0] | .2f }}, {{ c['kinds']['square']['error_without_equation']['wave']['8'][0] | .2f }}, {{ c['kinds']['square']['error_without_equation']['wave']['16'][0] | .2f }}, {{ c['kinds']['square']['error_without_equation']['wave']['32'][0] | .2f }}, {{ c['kinds']['square']['error_without_equation']['wave']['64'][0] | .2f }} | {{ c['kinds']['square']['median_error']['taught'][0] | .3f }} | {{ ci(c['kinds']['square']['readings_replaced_against']['wave']) | .0f }} |
| dry friction | {{ c['kinds']['dry']['error_without_equation']['smooth']['0'][0] | .2f }}, {{ c['kinds']['dry']['error_without_equation']['smooth']['8'][0] | .2f }}, {{ c['kinds']['dry']['error_without_equation']['smooth']['16'][0] | .2f }}, {{ c['kinds']['dry']['error_without_equation']['smooth']['32'][0] | .2f }}, {{ c['kinds']['dry']['error_without_equation']['smooth']['64'][0] | .2f }} | {{ c['kinds']['dry']['error_without_equation']['wave']['0'][0] | .2f }}, {{ c['kinds']['dry']['error_without_equation']['wave']['8'][0] | .2f }}, {{ c['kinds']['dry']['error_without_equation']['wave']['16'][0] | .2f }}, {{ c['kinds']['dry']['error_without_equation']['wave']['32'][0] | .2f }}, {{ c['kinds']['dry']['error_without_equation']['wave']['64'][0] | .2f }} | {{ c['kinds']['dry']['median_error']['taught'][0] | .3f }} | {{ ci(c['kinds']['dry']['readings_replaced_against']['wave']) | .0f }} |

The rate depends on the prior knowledge of the baseline and decreases when the equation is misspecified.
- **Two plain networks.** Tuned for forecasting, the network without the equation selects so strong a penalty that its forecast is practically zero: error {{ c['kinds']['right']['median_error']['plain'][0] | .3f }}. Tuned with readings in the forecast window, it fits the readings closely and leaves the truth when they stop; this network is the one in the picture, with an error of about 9 on the development springs.
- **The public study.** 200 noise draws of its setting. Typical error of the friction, network with equal weights over least squares: {{ ci(c['study']['network_1']['error_mu_over_least_squares']) | .3f }}; of the stiffness {{ ci(c['study']['network_1']['error_k_over_least_squares']) | .3f }}. The median errors have the ratios {{ ci(c['study']['network_1']['middle_error_over_least_squares'][0]) | .3f }} and {{ ci(c['study']['network_1']['middle_error_over_least_squares'][1]) | .3f }}. All four intervals are centred near 1: over many draws the two methods are level. With a hundred times more weight on the equation the ratios are {{ ci(c['study']['network_100']['error_mu_over_least_squares']) | .3f }} and {{ ci(c['study']['network_100']['error_k_over_least_squares']) | .3f }}: the network has become least squares, as [fact 3](THEORY.md) says. With a hundred times less they are {{ ci(c['study']['network_0.01']['error_mu_over_least_squares']) | .3f }} and {{ ci(c['study']['network_0.01']['error_k_over_least_squares']) | .3f }}.
- **Convergence check.** By fact 3 a network fit whose loss lies above that of least squares has not reached its minimum; it is restarted from new first guesses. After this check every fit passes.
- **Against the best possible.** No unbiased method can have a smaller spread than {{ c['study']['best_possible_spread'][0] | .3f }} for the friction and {{ c['study']['best_possible_spread'][1] | .2f }} for the stiffness (Cramér-Rao). Least squares has a typical error of {{ ci(c['study']['least_squares']['typical_error_mu']) | .3f }} and {{ ci(c['study']['least_squares']['typical_error_k']) | .2f }}: it sits at the bound, within the accuracy of 200 draws.
- **Drift of the friction.** On average the network with equal weights is off by {{ ci(c['study']['network_1']['mean_error_mu']) | .3f }} (truth 4), least squares by {{ ci(c['study']['least_squares']['mean_error_mu']) | .3f }}.
- **A real spring.** {{ c['real']['recordings'] }} recordings of one spring, filmed by a phone ([M. P. Moreno de Souza](https://doi.org/10.5281/zenodo.23121777)). All are repeats of the same spring. Least squares forecasts better in {{ c['real']['least_squares_better'] }}. In two recordings the tracking was lost for a moment: in recording 15 during the learning part, where the height jumps from about 17 to 73 pixels, and in recording 14 during the forecast. In recording 15 least squares then finds a negative friction (error {{ [r for r in real if r['name'] == 'measurement_15'][0]['least_squares'] | .2f }}); the network cannot, because its constants are positive by construction. With friction kept from going below zero, least squares wins {{ c['real']['better_with_friction_not_negative'] }}, its error in recording 15 falls to {{ [r for r in real if r['name'] == 'measurement_15'][0]['least_squares_friction_not_negative'] | .2f }}, and its median stays {{ np.median([r['least_squares_friction_not_negative'] for r in real]) | .3f }}. Median error {{ c['real']['median_error']['least_squares'] | .3f }} against {{ c['real']['median_error']['taught'] | .3f }}, and {{ c['real']['median_error']['plain'] | .2f }} without the equation. The phone app smooths its data: neighbouring errors are correlated ({{ c['real']['neighbouring_errors_correlation'] | .2f }}; among the readings we used, every third one, {{ c['real']['neighbouring_used_errors_correlation'] | .2f }}). So no error bars from these recordings are given.

## D. A network by hand, and its loss surface

![A blue valley in three dimensions. An orange line runs from the high plain down into the valley.](images/d_surface.png)

*Height is the logarithm of the loss. The training stops on the slope of the valley floor, before the lowest point of this plane.*

Digits, 1,000 for training. Network 64-32-16-10 with {{ timing['weights'] | ,d }} weights, momentum, 2,000 steps, ten training runs.

- **Equal to PyTorch.** After 500 steps from the same start the largest difference of any weight is {{ max(s['apart_after_500'] for s in d['seeds']) | .0e }}. {{ d['mean_and_interval']['test_accuracy'][0] * 100 | .1f }}% of new digits are read correctly.
- **Cost of a gradient.** Backpropagation gives all {{ timing['weights'] | ,d }} slopes for the price of {{ ci(timing['gradient_costs_passes']) | .1f }} passes through the network. Central differences try each weight twice and need {{ timing['passes_for_differences'] | ,d }} passes (one-sided differences {{ timing['weights'] + 1 | ,d }}, with less accuracy), so they cost {{ ci(timing['times_cheaper']) | ,.0f }} times as much (one core of a laptop). The whole gradient by differences, run once, took {{ timing['times_cheaper_measured'] | ,.0f }} times as long.
- **How the picture is made.** The plane holds the first two principal components of the path (Li and others 2018); the height is the logarithm of the loss on all training digits. The picture shows the first held-out run.

**What the picture suggests and what the full network shows:**

| what the picture suggests | measured on the full network |
|---|---|
| "The plane holds {{ 100 * d['mean_and_interval']['share_path'][0] | .0f }}% of the path, so it shows the structure of the training." | A random walk of the same length: {{ 100 * d['mean_and_interval']['share_walk'][0] | .0f }}%. The same steps in random order, so with the same drift: {{ 100 * d['mean_and_interval']['share_shuffled'][0] | .0f }}%. A high share reflects drift. |
| "The end lies in a bowl." | {{ d['mean_and_interval']['downhill_directions'][0] | .0f }} of {{ timing['weights'] }} directions still curve downwards. Of 10,000 random filter-normalised planes, {{ 100 * d['mean_and_interval']['planes_showing_downhill'][0] | .1f }}% show one. A tenth of the way through the training, with steeper ways down, it is {{ 100 * d['mean_and_interval']['early_planes_showing_downhill'][0] | .1f }}%. |
| "The path runs on this surface." | The path lies {{ 100 - 100 * d['mean_and_interval']['median_drawn_over_true'][0] | .0f }}% higher than drawn at a typical point, because the drawn point is only its shadow in the plane. |

The downhill directions at the end are gentle: the steepest has curvature {{ d['mean_and_interval']['lowest_curvature'][0] | .5f }}, against {{ d['mean_and_interval']['highest_curvature'][0] | .2f }} for the steepest upward one. Walking down the best of them lowers the loss from {{ d['mean_and_interval']['train_loss'][0] | .5f }} to {{ d['mean_and_interval']['loss_after_walking_down'][0] | .5f }}. The average curvature in a random plane follows from a formula ([fact 2](THEORY.md)): {{ d['mean_and_interval']['mean_curvature_formula'][0] | .4f }} by the formula, {{ d['mean_and_interval']['mean_curvature_measured'][0] | .4f }} measured.

## E. Direction of the next day

![Line chart from 2013 to 2023. One dollar in buy and hold becomes {{ e[shown]['net']['money']['same_close']['buy_and_hold']['one_dollar_becomes'] | .2f }}, with our forecasts {{ e[shown]['net']['money']['same_close']['up']['after_costs']['one_dollar_becomes'] | .2f }}, in the surest fifth {{ e[shown]['net']['money']['same_close']['best']['after_costs']['one_dollar_becomes'] | .2f }}.](images/e_money.png)

*"Our forecasts" holds everything that the model expects to rise tomorrow, "surest fifth" only the fifth with the highest probability.*

The 49 industry portfolios of the [Kenneth French library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), {{ e['industries']['net']['days'] | ,d }} trading days from 2013 to 2023, {{ e['industries']['net']['guesses'] | ,d }} forecasts. Learned on the five years before each test year. A fair coin has 50%.

| | says "up" | accuracy, % | "always up", % | difference, points | gain in log loss over the base rate |
|---|---|---|---|---|---|
| 49 industries, our network | {{ 100 * e['industries']['net']['says_up'] | .0f }}% | {{ ci(e['industries']['net']['accuracy'], 100) | .1f }} | {{ ci(e['industries']['net']['always_up'], 100) | .1f }} | {{ ci(e['industries']['net']['better_than_always_up'], 100) | .2f }} | {{ ci(e['industries']['net']['log_loss_gain_over_base_rate']) | .5f }} |
| 49 industries, boosted trees | {{ 100 * e['industries']['trees']['says_up'] | .0f }}% | {{ ci(e['industries']['trees']['accuracy'], 100) | .1f }} | {{ ci(e['industries']['trees']['always_up'], 100) | .1f }} | {{ ci(e['industries']['trees']['better_than_always_up'], 100) | .2f }} | {{ ci(e['industries']['trees']['log_loss_gain_over_base_rate']) | .5f }} |

Money, 5 basis points for each side, bought at the close that gives the signal. Buy and hold means equal shares at the start of a year and no trade until its end. The strategies restore equal shares every day; the small trades for that are not charged. Both conventions favour the strategies. The break-even cost is measured against equal shares every day, with the same average amount invested.

| | return a year | return for each unit of risk | one dollar becomes | money invested | break-even cost, basis points |
|---|---|---|---|---|---|
| buy and hold | {{ 100 * e[shown]['net']['money']['same_close']['buy_and_hold']['return_per_year'] | .1f }}% | {{ e[shown]['net']['money']['same_close']['buy_and_hold']['return_per_risk'] | .2f }} | {{ e[shown]['net']['money']['same_close']['buy_and_hold']['one_dollar_becomes'] | .2f }} | 100% | |
| equal shares, restored every day | {{ 100 * e[shown]['net']['money']['same_close']['equal_shares_every_day']['return_per_year'] | .1f }}% | {{ e[shown]['net']['money']['same_close']['equal_shares_every_day']['return_per_risk'] | .2f }} | {{ e[shown]['net']['money']['same_close']['equal_shares_every_day']['one_dollar_becomes'] | .2f }} | 100% | |
| our network: hold what should rise | {{ 100 * e[shown]['net']['money']['same_close']['up']['after_costs']['return_per_year'] | .1f }}% | {{ e[shown]['net']['money']['same_close']['up']['after_costs']['return_per_risk'] | .2f }} | {{ e[shown]['net']['money']['same_close']['up']['after_costs']['one_dollar_becomes'] | .2f }} | {{ 100 * e[shown]['net']['money']['same_close']['up']['money_invested'] | .0f }}% | {{ ci(e[shown]['net']['money']['same_close']['up']['even_cost_basis_points']) | .1f }} |
| our network: hold the fifth with the best chance | {{ 100 * e[shown]['net']['money']['same_close']['best']['after_costs']['return_per_year'] | .1f }}% | {{ e[shown]['net']['money']['same_close']['best']['after_costs']['return_per_risk'] | .2f }} | {{ e[shown]['net']['money']['same_close']['best']['after_costs']['one_dollar_becomes'] | .2f }} | 100% | {{ ci(e[shown]['net']['money']['same_close']['best']['even_cost_basis_points']) | .1f }} |
| the same, by boosted trees | {{ 100 * e[shown]['trees']['money']['same_close']['best']['after_costs']['return_per_year'] | .1f }}% | {{ e[shown]['trees']['money']['same_close']['best']['after_costs']['return_per_risk'] | .2f }} | {{ e[shown]['trees']['money']['same_close']['best']['after_costs']['one_dollar_becomes'] | .2f }} | 100% | {{ ci(e[shown]['trees']['money']['same_close']['best']['even_cost_basis_points']) | .1f }} |

- **Many industries, many tests.** Of the {{ e['industries']['many_tests']['tests'] }} pairs of industry and model none beats "always up" at the 5% level, even without a correction for multiple testing.

## Scope and conditions
- **Exchange rates** belong to these datasets, network sizes and noise levels. Other data give other rates; the measure stays the same.
- **A.** One set of pictures, 28 by 28, and a linear code as baseline. Two numbers keep the kind of trousers and bags and lose the difference between shirts, pullovers and coats.
- **B.** Distances between raw pixels. Label spreading gains where neighbours share a label: on digits at every number of labels, on clothes up to 50 labels, with a small loss from 200 labels on. On CIFAR-10 pixels it lowers the accuracy at every number of labels. Cross-validation inside the labels picks the better method in at least 99% of draws on digits, in 46 to 70% on clothes and in 69 to 100% on photos.
- **C.** Simulated springs with independent noise, and one real spring. Where the exact solution of the equation is known, direct least squares is as accurate as the network on simulated springs and more accurate in {{ c['real']['least_squares_better'] }} of {{ c['real']['recordings'] }} recordings of the real one. Under dry friction, which the equation leaves out, its value against the wave model falls to {{ round(c['kinds']['dry']['readings_replaced_against']['wave'][0]) }} reading.
- **D.** A network of {{ timing['weights'] | ,d }} weights, a size at which the whole Hessian can be computed.
- **E.** Past prices only, one country, two models. Model settings were selected on US single stocks, test years 2003 to 2012.
- **Evaluation.** Five elements were added or changed after the first evaluation on the held-out data. In part C: the Gaussian processes; two stronger penalties in the tuning of the network without the equation, on development springs; the restart of unconverged fits in the repetition of the public study; and the criterion for hypothesis C1, which now requires the whole interval to lie above 1. In part E: buy and hold now means equal shares at the start of each year and no trade until its end; the first evaluation used equal shares restored every day, which stays in the table. The rule that selects the stocks for choosing the settings of part E was also corrected, and the choice repeated on the years up to 2012. It returned the same settings, so the forecasts for the industries are unchanged.

## Hypotheses

| | Hypothesis | Result | Supported |
|---|---|---|---|
{{ hypothesis_table }}

Two further hypotheses concern single stocks, whose prices are not distributed with this repository; they are not evaluated here.

## Tests
`pytest` checks each method against a library or a closed form. `tests/mutation.py` changes one line of the code at a time; the tests detect {{ mutation['detected'] }} of {{ mutation['mutants'] }} changes.

## Code sources
- The network of part C starts from [harmonic-oscillator-pinn](https://github.com/benmoseley/harmonic-oscillator-pinn) by Ben Moseley (MIT); the head of [physics_net.py](../src/fiveideas/physics_net.py) lists the differences.
- Graph weights, Laplace learning and Poisson learning follow [GraphLearning](https://github.com/jwcalder/GraphLearning) by Jeff Calder (MIT) and are tested against it.
- Support vector machine, logistic regression and nearest neighbours: scikit-learn. Boosted trees: LightGBM. Automatic differentiation in part C: PyTorch.
