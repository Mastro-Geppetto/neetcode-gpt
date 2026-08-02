import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        z_new = np.subtract(z, np.max(z))
        z_new = np.exp(z_new)
        denominator = np.sum(z_new)
        result = np.divide(z_new, denominator)
        return np.round(result, 4)
