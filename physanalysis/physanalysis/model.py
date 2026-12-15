"""Composite model algebra for physanalysis fits.

Provides ``CompositeModel``, which wraps two models combined with an
arithmetic operator, and ``ScaledModel``, which scales a single component
by a free amplitude parameter.

Typical usage::

    from physanalysis.model import CompositeModel, ScaledModel

    signal     = ScaledModel(gauss,     name="signal")
    background = ScaledModel(exp_decay, name="background")
    total      = signal + background

    # total(x, N_sig, mu, sigma, N_bkg, lam)
    fit = Fit(total, x, y, yerr=dy, p0=[1000, 0.0, 1.0, 500, 0.5]).run()

Each ``ScaledModel`` prepends one amplitude parameter to its component's
parameter list. ``CompositeModel`` concatenates the parameter lists of
its two children in left-to-right order.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


class _ModelBase:
    """Mixin that provides +, -, * algebra on models."""

    def __add__(self, other):
        return CompositeModel(self, other, operator="+")

    def __sub__(self, other):
        return CompositeModel(self, other, operator="-")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            # scalar * model  →  FixedScaleModel
            return _FixedScaleModel(self, float(other))
        return CompositeModel(self, other, operator="*")

    def __rmul__(self, other):
        return self.__mul__(other)

    # Convenience: allow calling the model as a plain function
    def __call__(self, x, *parameters):
        return self.evaluate(x, *parameters)

    def evaluate(self, x, *parameters):
        raise NotImplementedError


class ScaledModel(_ModelBase):
    """A model component with a free amplitude prepended to its parameters.

    Parameters
    ----------
    model : callable
        Called as ``model(x, *component_params)``.
    name : str, optional
        Human-readable name used in ``parameter_names``.
    n_params : int, optional
        Number of component parameters *after* the amplitude. If omitted,
        the model is inspected via ``inspect.signature`` to count them.
    """

    def __init__(self, model: Callable, *, name: str = "component", n_params: int | None = None):
        if not callable(model):
            raise TypeError("model must be callable.")
        self._model = model
        self._name = name

        if n_params is None:
            import inspect
            sig = inspect.signature(model)
            # subtract 1 for the x argument
            n_params = max(0, len(sig.parameters) - 1)
        self._n_component = int(n_params)
        self._n_params = 1 + self._n_component  # amplitude + component params

    @property
    def n_params(self) -> int:
        """Total number of free parameters (amplitude + component params)."""
        return self._n_params

    @property
    def parameter_names(self) -> list[str]:
        prefix = self._name
        names = [f"N_{prefix}"]
        for i in range(self._n_component):
            names.append(f"{prefix}_p{i}")
        return names

    def evaluate(self, x, *parameters):
        if len(parameters) != self._n_params:
            raise ValueError(
                f"ScaledModel '{self._name}' expects {self._n_params} parameters, "
                f"got {len(parameters)}."
            )
        amplitude = parameters[0]
        component_params = parameters[1:]
        return amplitude * np.asarray(self._model(x, *component_params), dtype=float)


class _FixedScaleModel(_ModelBase):
    """Internal: a model multiplied by a fixed scalar (not a free parameter)."""

    def __init__(self, model: _ModelBase, scale: float):
        self._model = model
        self._scale = scale

    @property
    def n_params(self) -> int:
        return self._model.n_params

    @property
    def parameter_names(self) -> list[str]:
        return self._model.parameter_names

    def evaluate(self, x, *parameters):
        return self._scale * self._model.evaluate(x, *parameters)


class CompositeModel(_ModelBase):
    """Two models combined by an arithmetic operator.

    Parameters
    ----------
    left, right : callable or _ModelBase
        The two components. Plain callables are wrapped in an identity adapter
        that exposes their signature.
    operator : str
        One of ``'+'``, ``'-'``, ``'*'``.
    """

    _OPERATORS = {
        "+": np.add,
        "-": np.subtract,
        "*": np.multiply,
    }

    def __init__(self, left, right, *, operator: str = "+"):
        if operator not in self._OPERATORS:
            raise ValueError(f"operator must be one of {list(self._OPERATORS)}.")
        self._left = _wrap(left)
        self._right = _wrap(right)
        self._op = self._OPERATORS[operator]
        self._op_str = operator

    @property
    def n_params(self) -> int:
        return self._left.n_params + self._right.n_params

    @property
    def parameter_names(self) -> list[str]:
        return self._left.parameter_names + self._right.parameter_names

    def evaluate(self, x, *parameters):
        n_left = self._left.n_params
        left_params = parameters[:n_left]
        right_params = parameters[n_left:]
        left_val = np.asarray(self._left.evaluate(x, *left_params), dtype=float)
        right_val = np.asarray(self._right.evaluate(x, *right_params), dtype=float)
        return self._op(left_val, right_val)

    def __repr__(self):
        return f"CompositeModel({self._left!r} {self._op_str} {self._right!r})"


class _PlainCallableAdapter(_ModelBase):
    """Wraps a plain callable so it has n_params and parameter_names."""

    def __init__(self, fn: Callable):
        import inspect
        self._fn = fn
        sig = inspect.signature(fn)
        self._n_params = max(0, len(sig.parameters) - 1)
        self._param_names = [
            p for i, p in enumerate(sig.parameters) if i > 0
        ]

    @property
    def n_params(self) -> int:
        return self._n_params

    @property
    def parameter_names(self) -> list[str]:
        return self._param_names

    def evaluate(self, x, *parameters):
        return np.asarray(self._fn(x, *parameters), dtype=float)


def _wrap(obj) -> _ModelBase:
    if isinstance(obj, _ModelBase):
        return obj
    if callable(obj):
        return _PlainCallableAdapter(obj)
    raise TypeError(f"Cannot wrap {type(obj).__name__} as a model.")


__all__ = ["CompositeModel", "ScaledModel"]
