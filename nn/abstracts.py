from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt

from .errors import NotBackwardedError, NotForwardedError
from .utils import check_shape


class Layer(ABC):
    def __init__(self):
        self._inp_cache = None
        self._delta_cache = None

    def _cache_inp(self, value: npt.NDArray):
        value = np.asarray(value, dtype=np.float64)

        if self._inp_cache is not None:
            check_shape(value, self._inp_cache.shape)

        self._inp_cache = value

    def _cache_delta(self, value: npt.NDArray):
        value = np.asarray(value, dtype=np.float64)

        if self._delta_cache is not None:
            check_shape(value, self._delta_cache.shape)

        self._delta_cache = value

    def _validate_inp(self, inp: npt.NDArray):
        pass

    def _validate_delta(self, delta: npt.NDArray):
        pass

    @abstractmethod
    def _backward(self, delta: npt.NDArray, inp: npt.NDArray) -> npt.NDArray:
        # doesn't perform validation
        pass

    def backward(self, delta: npt.NDArray) -> npt.NDArray:
        delta = np.asarray(delta, dtype=np.float64)

        if self._inp_cache is None:
            raise NotForwardedError("No forward happened")

        self._validate_delta(delta)
        self._cache_delta(delta)

        return self._backward(delta, self._inp_cache)

    @abstractmethod
    def _forward(self, inp: npt.NDArray) -> npt.NDArray:
        # doesn't perform validation
        pass

    def forward(self, inp: npt.NDArray) -> npt.NDArray:
        inp = np.asarray(inp, dtype=np.float64)

        self._validate_inp(inp)
        self._cache_inp(inp)

        return self._forward(inp)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}()"

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)


class ParametricLayer(Layer):
    def __init__(self, param: npt.NDArray):
        super().__init__()
        self._param = np.asarray(param, dtype=np.float64)

    @abstractmethod
    def _grad(self, delta: npt.NDArray, inp: npt.NDArray) -> npt.NDArray:
        pass

    @property
    def grad(self):
        if self._delta_cache is None:
            raise NotBackwardedError("No backward happened")

        if self._inp_cache is None:
            raise NotForwardedError("No forward happened")

        return self._grad(self._delta_cache, self._inp_cache)

    @property
    def param(self):
        return self._param

    @param.setter
    def param(self, value: npt.NDArray):
        value = np.asarray(value, dtype=np.float64)
        check_shape(value, self.param.shape)

        self._param = value


    def __str__(self) -> str:
        return f"{self.__class__.__name__}()"
