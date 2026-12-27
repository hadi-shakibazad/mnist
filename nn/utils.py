import numpy.typing as npt


def check_shape(arr: npt.NDArray, expected: tuple):
    """expected is a tuple where None means 'any size'."""

    if arr.ndim != len(expected):
        raise ValueError(f"Expected {len(expected)}D, got {arr.ndim}D")

    for axis, (actual, want) in enumerate(zip(arr.shape, expected)):
        if want is not None and actual != want:
            raise ValueError(f"Axis {axis}: expected {want}, got {actual}")
