# Example

`fifty_labels.py` names 1,747 handwritten digits from 50 labels, with the unlabelled digits and without them. `fifty_labels.ipynb` is the same example as a notebook with saved output.

The digits come with scikit-learn, so nothing is downloaded.

## With your own data

```python
from fiveideas.labels import fill_in

names = fill_in(X, known, neighbours=5, alpha=0.95)
```

| You supply | Form |
|---|---|
| `X` | one row of numbers for each item, all on the same scale; no gaps |
| `known` | the label of each item, a whole number from 0 up, or -1 if unknown |
| `neighbours` | number of nearest neighbours in the graph |
| `alpha` | weight of the neighbours against the known labels, between 0 and 1 |

The result is one label for each item; known labels stay as they are. The two default settings were selected on MNIST.

## Conditions

- **Neighbours must share labels.** The gain follows the share of links that join the same class: 98% on digits, 25% on raw CIFAR-10 pixels, where the method lowers the accuracy. Inspect some items with their nearest neighbours first.
- **Few labels.** On pictures of clothes the gain ends at about 100 labels.
- **Balanced classes.** With half of the classes ten times rarer, about a third of the gain remains.
- **Up to about 20,000 items.** All pairwise distances are kept in memory.

The measurements: [DETAILS.md](../docs/DETAILS.md#b-what-unlabelled-pictures-are-worth).
