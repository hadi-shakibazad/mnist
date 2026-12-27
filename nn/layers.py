from collections.abc import Sequence
from typing import Any, overload

import numpy as np
import numpy.typing as npt

from .abstracts import Layer, ParametricLayer
from .utils import check_shape


class ParameterView(Sequence):
    def __init__(self, layers):
        self._layers = layers

    @overload
    def __getitem__(self, index: int) -> Any: ...

    @overload
    def __getitem__(self, index: slice) -> Any: ...

    def _get(self, layer):
        if isinstance(layer, ParametricLayer):
            return layer.param

        elif isinstance(layer, Sequential):
            return layer.params

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            return [self._get(layer) for layer in self._layers[index]]
        return self._get(self._layers[index])

    def _set(self, layer: Layer | ParametricLayer, param: npt.NDArray) -> None:
        if isinstance(layer, ParametricLayer):
            layer.param = param
        elif param is not None:
            raise AttributeError(f"{type(layer).__name__} has no parameter")

    def __setitem__(self, index: int | slice, value: Any) -> None:
        if isinstance(index, slice):
            raise TypeError("slice not supported")
        self._set(self._layers[index], value)

    def __repr__(self) -> str:
        return repr(list(self))

    def __len__(self) -> int:
        return len(self._layers)

class GradientView(Sequence):
    def __init__(self, layers: list[Layer | ParametricLayer]):
        self._layers = layers

    @overload
    def __getitem__(self, index: int) -> Any: ...

    @overload
    def __getitem__(self, index: slice) -> Any: ...

    def _get(self, layer):
        if isinstance(layer, ParametricLayer):
            return layer.grad

        elif isinstance(layer, Sequential):
            return layer.grads

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            return tuple(self._get(layer) for layer in self._layers[index])
        return self._get(self._layers[index])

    def __repr__(self) -> str:
        return repr(tuple(self))

    def __len__(self) -> int:
        return len(self._layers)

class Sequential(Sequence):
    def __init__(self, *args):
        self._layers = list(args)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return type(self)(*self._layers[index])
        return self._layers[index]

    def __len__(self):
        return len(self._layers)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({', '.join(map(str, self))})"

    @property
    def params(self):
        return ParameterView(self._layers)

    @params.setter
    def params(self, values):
        self.params[:] = values

    @property
    def grads(self):
        return GradientView(self._layers)

    def forward(self, inp: npt.NDArray):
        out = np.asarray(inp, dtype=np.float64)
        for layer in self:
            out = layer(out)
        return out

    def backward(self, delta: npt.NDArray):
        new_delta = np.asarray(delta, dtype=np.float64)
        for layer in reversed(self):
            new_delta = layer.backward(new_delta)
        return new_delta

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)


class Weight(ParametricLayer):
    def __init__(self, in_features: int, out_features: int):
        self._in_features = in_features
        self._out_features = out_features

        super().__init__(
            param=np.random.rand(out_features, in_features)
        )

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.in_features}, {self.out_features})"

    @property
    def in_features(self):
        return self._in_features

    @property
    def out_features(self):
        return self._out_features

    def _validate_inp(self, inp):
        check_shape(inp, (self.in_features,))

    def _validate_delta(self, delta):
        check_shape(delta, (self.out_features,))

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
            param=np.random.rand(in_features,)
        )

    @property
    def in_features(self):
        return self._in_features

    def _validate_inp(self, inp):
        check_shape(inp, (self.in_features,))

    def _validate_delta(self, delta):
        check_shape(delta, (self.in_features,))

    def _forward(self, inp):
        return inp + self.param

    def _backward(self, delta, inp):
        return delta

    def _grad(self, delta, inp):
        return delta

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.in_features})"


class ReLU(Layer):
    def __init__(self):
        super().__init__()

    def _forward(self, inp):
        return np.maximum(0, inp)

    def _backward(self, delta, inp):
        return (inp > 0).astype(inp.dtype) * delta


class Linear(Sequential):
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features

        super().__init__(
            Weight(in_features, out_features),
            Bias(out_features),
        )

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.in_features}, {self.out_features})"
