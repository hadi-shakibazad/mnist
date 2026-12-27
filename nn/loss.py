from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt

from nn.utils import check_shape


class Loss(ABC):
    @abstractmethod
    def _delta(self, y_pred: npt.NDArray, y_true: npt.NDArray) -> npt.NDArray:
        pass

    @abstractmethod
    def _loss(self, y_pred: npt.NDArray, y_true: npt.NDArray) -> float:
        pass

    def _validate(self, y_pred: npt.NDArray, y_true: npt.NDArray):
        pass

    def delta(self, y_pred: npt.NDArray, y_true: npt.NDArray):
        self._validate(y_pred, y_true)

        return self._delta(y_pred, y_true)

    def __call__(self, y_pred: npt.NDArray, y_true: npt.NDArray):
        self._validate(y_pred, y_true)

        return self._loss(y_pred, y_true)


class MSE(Loss):
    def __init__(self) -> None:
        super().__init__()

    def _validate(self, y_pred, y_true):
        n = y_pred.shape[0]

        check_shape(y_pred, (n,))
        check_shape(y_true, (n,))

    def _loss(self, y_pred, y_true):
        return np.mean((y_pred - y_true) ** 2)

    def _delta(self, y_pred, y_true):
        return 2 * (y_pred - y_true) / y_pred.shape[0]
