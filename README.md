# Iris Flower Classification

This project predicts the species of an iris flower (*setosa*, *versicolor* or *virginica*) from its sepal and petal measurements. I compared three classifiers and saved a tuned **Decision Tree** as the final model.

## Data

I used scikit-learn's built-in Iris dataset: 150 flowers, 4 features and 50 flowers per species. I held out 30 flowers (20%) for validation, using a stratified split.

The pairplot shows that *setosa* separates cleanly, while *versicolor* and *virginica* overlap slightly. Petal length and petal width separate the species best.

## Results

| Model | Validation accuracy | Validation macro F1 | 5-fold CV accuracy (all 150 flowers) |
|---|---|---|---|
| KNN (k=3, scaled) | 93.3% | 0.93 | 95.3% |
| Decision Tree (max_depth=3) | 96.7% | 0.97 | 96.0% |
| SVM (RBF, scaled) | 96.7% | 0.97 | **96.7%** |

Because the classes are balanced, accuracy is a fair headline metric. Every validation error was a mix-up between *versicolor* and *virginica*.

I then tuned the Decision Tree with `GridSearchCV` on the 120 training flowers:

- **Best settings:** `criterion='gini'`, `max_depth=4`, `min_samples_leaf=1`, `min_samples_split=2`
- **Cross-validation accuracy (training set only):** 94.2%
- **Validation accuracy:** 93.3% (28 of 30 correct)

## Why I chose the Decision Tree

SVM had the highest cross-validation accuracy, so I did not choose the tree on accuracy alone. I chose it because:

1. **It is easy to explain.** Each prediction follows a short set of if/else rules on the flower's measurements. An RBF SVM has no equivalent simple explanation.
2. **It relies on the features that matter.** Petal length and petal width account for about 98% of the tree's feature importance, which matches the pairplot.
3. **It is simple to use.** It needs no feature scaling, and it provides the class probabilities that the prediction function returns.
4. **The accuracy cost is small.** In the initial comparison, the tree and SVM tied on validation, and their cross-validation scores differed by 0.7 percentage points, about 1 flower in 150.

**The trade-off:** tuning did not improve the validation score. The tuned tree got 2 of 30 flowers wrong, and the depth-3 tree got 1 wrong. One flower is too small a difference to rank them reliably. If accuracy were the only goal, I would choose the SVM.

## Usage

Install the requirements:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

Run all the cells in `Iris_Flower_Classification_Model_.ipynb`. This trains the models, saves `best_dt_model.pkl` and defines `classify_iris`:

```python
classify_iris(sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2)
# (0, 1.0) -> class 0 (setosa), confidence 1.0
```

Measurements are in centimetres. Classes are 0 = *setosa*, 1 = *versicolor* and 2 = *virginica*.

## Limitations

- The validation set has only 30 flowers, so one mistake changes accuracy by 3.3 percentage points.
- Confidence is the share of training flowers of the predicted species in the tree's final leaf. It is usually 1.0, even for some wrong predictions, so it should not be read as certainty.
