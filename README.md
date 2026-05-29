# KNN Breast Cancer Classifier

> Completed as part of **CS 7267: Machine Learning** (graduate course), Kennesaw State University, Fall 2024.

A K-Nearest Neighbors classifier built from scratch in NumPy, validated against scikit-learn on the Wisconsin Breast Cancer dataset. The from-scratch version matches scikit-learn's accuracy exactly across every value of k I tested.

## The problem

Given 30 numeric measurements of a cell nucleus from a breast mass, predict whether the mass is benign or malignant. This is the Wisconsin Diagnostic Breast Cancer dataset, a standard binary classification benchmark.

## Approach

KNN classifies a point by looking at its k closest neighbors in the training set and taking a majority vote. There's no training phase — the work happens at prediction time.

Three steps:

1. **Normalize.** The features live on wildly different scales. One column ranges from about 143 to 2500; another from 0.05 to 0.16. Without normalization, the large-range feature dominates the distance calculation and the small one is ignored. I apply min-max scaling so every feature sits between 0 and 1.
2. **Split** 70% train / 30% test.
3. **Classify** with Euclidean distance and a majority vote, for k = 3, 5, 7, and 9.

I then ran scikit-learn's `KNeighborsClassifier` on the same split to confirm the from-scratch implementation was correct.

## Results

| k | From-scratch accuracy | scikit-learn accuracy |
|---|----------------------|----------------------|
| 3 | 97.3% | 97.3% |
| 5 | 97.3% | 97.3% |
| 7 | 97.3% | 97.3% |
| 9 | 96.7% | 96.7% |

The two implementations agree to four decimal places, which is the result I was after — it means the hand-written distance and voting logic is correct.

![Accuracy vs k](assets/p2_accuracy.png)

Accuracy is stable from k=3 to k=7 and dips slightly at k=9 as the larger neighborhood starts pulling in points across the class boundary. The confusion matrix at k=3 shows the errors are split between the two classes rather than concentrated in one:

![Confusion matrix](assets/p2_confusion.png)

## Run it

```bash
pip install -r requirements.txt
python src/knn_classifier.py
```

Prints accuracy for each k for both implementations and shows a confusion matrix per k.

## What I'd improve

In a medical setting, a false negative (calling a malignant mass benign) is far more costly than a false positive. Plain accuracy hides that. I'd report sensitivity and precision alongside it and tune the decision toward catching malignant cases. Distance-weighted voting, where closer neighbors count more, would likely also help at higher k.

## Notes

The dataset is the public UCI Wisconsin Diagnostic Breast Cancer set.
