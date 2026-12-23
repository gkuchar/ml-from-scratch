import numpy as np
from numpy.typing import NDArray
import math

class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        
        maxx = np.max(z)
        summ = np.sum(math.e**(z - maxx))

        z = ((math.e**(z - maxx)) / summ)

        return np.round(z, 4)
