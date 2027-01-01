"""Name 1,747 handwritten digits from 50 labels, with and without the unlabelled ones. Under a minute, no download."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

from fiveideas.labels import draw_labels, fill_in, kernel_machine, squared_distances

# 1. The digits, 8 by 8 pixels each. Only 50 of them keep their label; -1 means "unknown".
#    Which 50? Of the 100 random draws in the study, this one (number 76) comes closest to the average result.
#    With your own data, supply the same two arrays: numbers for each item, and the labels you have.
X, truth = load_digits(return_X_y=True)
labelled = draw_labels(truth, 50, np.random.default_rng([0, 50, 76]))
known = np.full(len(X), -1)
known[labelled] = truth[labelled]

# 2. With the unlabelled digits: every label spreads to the nearest neighbours.
spread = fill_in(X, known)

# 3. Without them: a support vector machine, the best labels-only classifier of the study on this set,
#    trained on the same 50 labels and then on more.
hidden = known == -1
distances = squared_distances(X)


def labels_only(count):
    rows = np.concatenate([labelled, np.random.default_rng(1).permutation(np.flatnonzero(hidden))[:count - 50]])
    guess = kernel_machine(X, distances, rows, truth, C=100, g=0.3)
    unseen = np.setdiff1d(np.arange(len(X)), rows)
    return guess, np.mean(guess[unseen] == truth[unseen])


alone, right = labels_only(50)
print(f"50 labels and the unlabelled digits: {np.mean(spread[hidden] == truth[hidden]):.1%} right")
print(f"50 labels alone:                     {right:.1%} right")
for count in (100, 200, 400):
    print(f"{count} labels alone:                    {labels_only(count)[1]:.1%} right")

# 4. One picture: the first 24 digits on which the two disagree. Blue is right, orange is wrong.
cases = np.flatnonzero(hidden & (spread != alone))[:24]
fig, axes = plt.subplots(3, 8, figsize=(12, 6.4))
fig.suptitle("Left: labels only. Right: with the unlabelled digits", fontsize=26)
for ax in axes.flat:
    ax.axis("off")
for ax, i in zip(axes.flat, cases):
    ax.imshow(X[i].reshape(8, 8), cmap="gray_r")
    for guess, place in ((alone[i], 0.2), (spread[i], 0.8)):
        ax.text(place, 1.06, str(guess), transform=ax.transAxes, ha="center", fontsize=26, weight="bold", color="#0B4F9E" if guess == truth[i] else "#C8440A")
fig.tight_layout()
picture = Path(__file__).with_name("fifty_labels.png")
fig.savefig(picture, dpi=80)
print("picture saved:", picture.name)
