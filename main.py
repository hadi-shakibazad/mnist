from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt


def check_shape(arr: npt.NDArray, expected: tuple):
    """expected is a tuple where None means 'any size'."""

    if arr.ndim != len(expected):
        raise ValueError(f"Expected {len(expected)}D, got {arr.ndim}D")

    for axis, (actual, want) in enumerate(zip(arr.shape, expected)):
        if want is not None and actual != want:
            raise ValueError(f"Axis {axis}: expected {want}, got {actual}")


class NotForwardedError(RuntimeError):
    """Raised when backward() is called before forward()."""


class NotBackwardedError(RuntimeError):
    """Raised when grad() is called before backward()."""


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

    def __call__(self, inp: npt.NDArray) -> npt.NDArray:
        inp = np.asarray(inp, dtype=np.float64)

        return self.forward(inp)


class ParametricLayer(Layer):
    def __init__(self, param: npt.NDArray):
        self._param = np.asarray(param, dtype=np.float64)

    @abstractmethod
    def _grad(self, delta: npt.NDArray, inp: npt.NDArray) -> npt.NDArray:
        pass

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


class Weight(ParametricLayer):
    def __init__(self, in_features: int, out_features: int):
        self._in_features = in_features
        self._out_features = out_features

        super().__init__(
            param=np.random.rand(out_features, in_features)
        )

    @property
    def in_features(self):
        return self._in_features

    @property
    def out_features(self):
        return self._out_features

    def _validate_inp(self, inp):
        check_shape(inp, (self.in_features, 1))

    def _validate_delta(self, delta):
        check_shape(delta, (self.out_features, 1))

    def _forward(self, inp):
        return self.param @ inp

    def _backward(self, delta, inp):
        return self.param.T @ delta

    def _grad(self, delta, inp):
        return delta @ inp.T


class Bias(ParametricLayer):
    def __init__(self, in_features: int):
        self._in_features = in_features

        super().__init__(
            param=np.random.rand(in_features, 1)
        )

    @property
    def in_features(self):
        return self._in_features

    def _validate_inp(self, inp):
        check_shape(inp, (self.in_features, 1))

    def _validate_delta(self, delta):
        check_shape(delta, (self.in_features, 1))

    def _forward(self, inp):
        return inp + self.param

    def _backward(self, delta, inp):
        return delta

    def _grad(self, delta, inp):
        return delta


class ReLU(Layer):
    def __init__(self):
        super().__init__()

    def _forward(self, inp):
        return np.maximum(0, inp)

    def _backward(self, delta, inp):
        return (inp > 0).astype(inp.dtype) * delta


class Sequential:
    def __init__(self, *args):
        self._layers: list[Layer | ParametricLayer] = list(args)

    @property
    def layers(self):
        return self._layers

    @property
    def param(self):
        return [
            layer.param
            for layer in self.layers
            if isinstance(layer, ParametricLayer)
        ]

    @property
    def grad(self):
        return [
            layer.grad
            for layer in self.layers
            if isinstance(layer, ParametricLayer)
        ]

    def update(self, alpha):
        for layer in self.layers:
            if isinstance(layer, ParametricLayer):
                layer.param += layer.grad * alpha

    def forward(self, inp: npt.NDArray):
        out = inp.copy()
        for layer in self.layers:
            out = layer(out)

        return out

    def backward(self, delta: npt.NDArray):
        new_delta = delta.copy()
        for layer in reversed(self.layers):
            new_delta = layer.backward(new_delta)

        return new_delta

class Linear(Sequential):
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features

        super().__init__(
            Weight(in_features, out_features),
            Bias(out_features),
        )
