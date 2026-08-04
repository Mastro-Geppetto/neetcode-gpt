import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: add a small epsilon (1e-7) to y_pred to avoid log(0)
        # return round(your_answer, 4)
        epsilon = np.power(10.0, -7)
        y_pred = np.add(y_pred, epsilon)
        # gather parts
        by_n = np.divide(-1,np.size(y_pred))
        part_1 = np.multiply(y_true , np.log(y_pred))
        part_2 = np.multiply(
                    np.subtract(1,y_true),
                    np.log(np.subtract(1,y_pred)))
        #print(by_n, part_1, part_2, "\n", np.size(part_1),np.size(part_2))
        return np.round(
                np.multiply(
                by_n,
                np.sum([part_1, part_2])),
                4
        )

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: add a small epsilon (1e-7) to y_pred to avoid log(0)
        # return round(your_answer, 4)
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1-epsilon)
        # loss
        loss = -np.mean( np.sum( y_true * np.log(y_pred), axis=1 ) )
        return np.round(loss,4)
