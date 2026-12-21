"""The estimator base class: stating a parameter-mapping problem, fitting and mapping.

What is unknown, over what range, and how noisy belongs to :meth:`Estimator.fit`,
so one estimator can be refitted over a different sampling::

    fitter = PERK(model, n_features=1000)
    fitter.fit(T1=(200.0, 3000.0), T2=(10.0, 300.0), noise_std=0.01)
    maps = fitter(volume)

Training signals are simulated from the model. Alternatively
``fit(signals=..., parameters=...)`` takes arrays, and ``map`` then returns the
parameter columns as a tensor rather than named maps.
"""

from __future__ import annotations

__all__ = ["Estimator"]

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import torch

from .. import _execution
from .._model import SignalModel
from .._subspace import Subspace

#: How many samples are simulated at once while a training set is drawn.
_CHUNK = 4096
#: Training draws, where nothing states a grid of its own.
_SAMPLES = 10_000


class Estimator(torch.nn.Module, ABC):
    """Base interface for quantitative MRI parameter estimation.

    Subclasses implement ``_fit_arrays`` and ``_estimate_arrays``; the base
    class handles training data, subspace projection and named parameter maps.

    Parameters
    ----------
    model : SignalModel, default=None
        The sequence being inverted, with every property that is neither
        unknown nor measured separately already fixed. Omit to fit from signals.

    Attributes
    ----------
    model : SignalModel or None
        The sequence being inverted.
    noise_std : float or torch.Tensor
        Training noise standard deviation passed to :meth:`fit`.
    rank : int or None
        Subspace rank passed to :meth:`fit`.
    seed : int or None
        Training-draw seed passed to :meth:`fit`.
    unknown : tuple of str
        Names of the estimated parameters, in output order.
    known : tuple of str
        Names of independently measured parameters, in input order.
    subspace : Subspace or None
        Temporal basis used for estimation.
    fitted : bool
        Whether the estimator is ready to estimate parameters.

    Examples
    --------
    >>> import torch
    >>> from blochsim.estimators import Estimator, LookupTable
    >>> table: Estimator = LookupTable(
    ...     signals=torch.tensor([[0.0], [1.0]]),
    ...     parameters=torch.tensor([[100.0], [200.0]]),
    ... )
    >>> table(torch.tensor([[0.5]]))
    tensor([[150.]])
    """

    def __init__(self, model: SignalModel | None = None) -> None:
        super().__init__()
        self.model = model
        self.noise_std: float | torch.Tensor = 0.0
        self.rank: int | None = None
        self.seed: int | None = None
        self._unknown: dict[str, Any] = {}
        self._known: dict[str, Any] = {}
        self._subspace: Subspace | None = None
        self._fitted = False

    @property
    def unknown(self) -> tuple[str, ...]:
        """Names of the estimated parameters, in output order."""
        return tuple(self._unknown)

    @property
    def known(self) -> tuple[str, ...]:
        """Names of externally measured parameters, in input order."""
        return tuple(self._known)

    @property
    def subspace(self) -> Subspace | None:
        """The temporal basis in use, or ``None`` when working on the full contrasts."""
        return self._subspace

    @property
    def fitted(self) -> bool:
        """Whether the estimator is ready to estimate parameters."""
        return self._fitted

    # -- fitting ---------------------------------------------------------

    def fit(
        self,
        unknown: Mapping[str, Any] | None = None,
        *,
        known: Mapping[str, Any] | None = None,
        noise_std: float | torch.Tensor = 0.0,
        rank: int | None = None,
        subspace: Subspace | None = None,
        seed: int | None = None,
        samples: int | None = None,
        chunk: int = _CHUNK,
        signals: torch.Tensor | None = None,
        parameters: torch.Tensor | None = None,
        **ranges: Any,
    ) -> Any:
        """Train the estimator over the specified tissue parameter distributions.

        Generate training signals using the model, or supply an
        existing training set as ``signals`` and ``parameters``.

        Parameters
        ----------
        unknown : mapping, default=None
            Unknown parameter ranges (sampled uniformly) or arrays of values.
            Mapping order determines output order. Equivalent to ``ranges``.
        known : mapping or torch.Tensor, default=None
            Ranges or sample arrays for measured parameters; supply their measured
            maps to the estimator. A tensor of columns when training from arrays.
        noise_std : float or torch.Tensor, default=0.0
            Standard deviation of the noise added to training signals, in
            signal units (a fully relaxed voxel is 1).
        rank : int, default=None
            Fit a temporal :class:`~blochsim.Subspace` of this rank to the
            training signals and work in it. Not with ``subspace``.
        subspace : Subspace, default=None
            Work in a basis fitted elsewhere. Not with ``rank``.
        seed : int, default=None
            Seed of the training draw.
        samples : int, default=None
            Number of training samples. Defaults to the length of supplied property
            arrays, or 10000 if none are supplied.
        chunk : int, default=4096
            Samples simulated at a time.
        signals : torch.Tensor, default=None
            Training signals ``(samples, contrasts)`` used instead of simulating.
        parameters : torch.Tensor, default=None
            Unknowns ``(samples, unknowns)`` accompanying ``signals``.
        **ranges
            Unknown properties as keywords, as for ``unknown``.

        Returns
        -------
        Estimator
            This estimator, fitted.

        Raises
        ------
        RuntimeError
            If there are no signals and no model to simulate them.
        ValueError
            If a name is both unknown and known, a range is not a pair,
            ``rank`` is not positive, or both ``rank`` and ``subspace`` are
            given.
        """
        properties = {**(unknown or {}), **ranges}
        measured = known if isinstance(known, Mapping) else None
        overlap = set(properties) & set(measured or ())
        if overlap:
            raise ValueError(f"{sorted(overlap)} cannot be both unknown and known")
        if rank is not None and rank < 1:
            raise ValueError(f"rank must be positive, got {rank}")
        if rank is not None and subspace is not None:
            raise ValueError(
                "give a rank to fit a basis here, or a subspace to work in one "
                "fitted elsewhere -- not both"
            )
        self._subspace = subspace
        if properties:
            self._unknown = dict(properties)
        if measured is not None:
            self._known = dict(measured)
        self.noise_std = noise_std
        self.rank = rank
        self.seed = seed

        if signals is None:
            if self.model is None:
                raise RuntimeError(
                    "nothing to fit from: give this estimator the model "
                    "it is inverting, or hand fit() the signals directly"
                )
            if not self._unknown:
                raise ValueError("name at least one property to estimate")
            if samples is None:
                samples = self._stated_samples() or _SAMPLES
            self._fit_simulated(samples, chunk=chunk, rank=rank, noise_std=noise_std)
        else:
            given = known if isinstance(known, torch.Tensor) else None
            if self._subspace is not None:
                signals = self._subspace.project(torch.as_tensor(signals))
            self._fit_arrays(signals, parameters, given, noise_std=noise_std)
        self._fitted = True
        return self

    def _fit_simulated(
        self,
        samples: int,
        *,
        chunk: int,
        rank: int | None,
        noise_std: float | torch.Tensor,
    ) -> None:
        """Simulate a training set, fit a basis over it if asked, then fit to it.

        The signals live only for the length of this call. They are what a
        basis is estimated from and what the method is fitted to, and nothing
        holds them afterwards.
        """
        signals, parameters, known = self.training_set(samples, chunk=chunk)
        if rank is not None:
            self._subspace = Subspace(signals, rank)
        if self._subspace is not None:
            signals = self._subspace.project(signals)
        self._fit_arrays(signals, parameters, known, noise_std=noise_std)

    # -- the training set ------------------------------------------------

    def _stated_samples(self) -> int | None:
        """How many samples the given value arrays already fix, if any.

        Grids stated outright -- which is how a lookup table is built -- carry
        their own length, and repeating it as ``samples`` would be one more
        place for it to disagree. ``None`` where everything is a range to draw
        from, which fixes nothing.
        """
        lengths = {
            torch.as_tensor(spec).reshape(-1).numel()
            for spec in (*self._unknown.values(), *self._known.values())
            if not (isinstance(spec, (tuple, list)) and len(spec) == 2)
        }
        lengths.discard(1)
        if len(lengths) > 1:
            raise ValueError(
                f"properties given as values disagree on length: {sorted(lengths)}"
            )
        if not lengths:
            return None
        return int(lengths.pop())

    def training_set(
        self, samples: int, *, chunk: int = _CHUNK
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Simulate a training set from the properties given to :meth:`fit`.

        Parameters
        ----------
        samples : int
            Number of tissues to draw.
        chunk : int, default=4096
            Samples simulated at a time.

        Returns
        -------
        tuple
            ``(signals, parameters, known)``; ``known`` is ``None`` when
            nothing is measured separately.

        Raises
        ------
        RuntimeError
            If there is no model, or no unknowns have been named.
        ValueError
            If ``samples`` or ``chunk`` is not positive, or a property given as
            values has the wrong length.
        """
        if self.model is None:
            raise RuntimeError(
                "this estimator has no model to simulate from; give one "
                "when it is made, or hand fit() the signals directly"
            )
        if not self._unknown:
            raise RuntimeError(
                "this estimator has not been told what is unknown; name the "
                "properties when fit() is called"
            )
        if samples < 1:
            raise ValueError(f"samples must be positive, got {samples}")
        if chunk < 1:
            raise ValueError(f"chunk must be positive, got {chunk}")
        drawn, parameters, known = self._draw_parameters(samples)
        pieces = []
        for start in range(0, samples, chunk):
            stop = min(start + chunk, samples)
            given = {name: value[start:stop] for name, value in drawn.items()}
            pieces.append(torch.as_tensor(self.model(**given)))
        signals = torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
        return signals, parameters, known

    def _draw_parameters(
        self, samples: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
        """The tissue a training set covers, before anything is simulated."""
        generator = torch.Generator()
        if self.seed is not None:
            generator.manual_seed(int(self.seed))
        drawn = {
            name: _draw(name, spec, samples, generator)
            for name, spec in (*self._unknown.items(), *self._known.items())
        }
        parameters = torch.stack([drawn[name] for name in self._unknown], dim=-1)
        known = (
            torch.stack([drawn[name] for name in self._known], dim=-1)
            if self._known
            else None
        )
        return drawn, parameters, known

    # -- mapping ---------------------------------------------------------

    def __call__(
        self,
        volume: Any,
        known: Any = None,
        *,
        coefficients: bool = False,
        uncertainty: bool = False,
        execution: Any = None,
    ) -> Any:
        """Estimate maps from measured signals or subspace coefficients.

        Parameters
        ----------
        volume : array-like
            Measured signals (..., contrasts) or coefficients (..., rank).
        known : mapping or torch.Tensor, default=None
            Independently measured parameters.
        coefficients : bool, default=False
            Interpret the input in the fitted subspace.
        uncertainty : bool, default=False
            Return estimated uncertainty alongside maps (PERK).
        execution : str or torch.device, default=None
            Device placement policy.

        Returns
        -------
        dict or torch.Tensor
            Named maps or parameter columns; with uncertainty, a pair.
        """
        return super().__call__(
            volume,
            known,
            coefficients=coefficients,
            uncertainty=uncertainty,
            execution=execution,
        )

    def forward(
        self,
        volume: Any,
        known: Any = None,
        *,
        coefficients: bool = False,
        uncertainty: bool = False,
        execution: Any = None,
    ) -> Any:
        """Estimate tissue parameters from a measured volume.

        Parameters
        ----------
        volume : array-like
            Measured signal array of shape (..., contrasts), or (..., rank)
            when coefficients is true.
        known : mapping or torch.Tensor, default=None
            Independently measured parameter maps specified during training.
        coefficients : bool, default=False
            Input already consists of coefficients in the fitted subspace.
        uncertainty : bool, default=False
            Also return per-parameter uncertainty. PERK estimates total error
            incorporating its training prior and noise.
        execution : str or torch.device, default=None
            Device or device selection policy for per-voxel estimation.

        Returns
        -------
        dict or torch.Tensor
            Named maps or parameter columns. If uncertainty is true, return
            (maps, uncertainties).
        """
        if execution is not None:
            with _execution.execution_device(execution):
                return self(
                    volume, known, coefficients=coefficients, uncertainty=uncertainty
                )
        if coefficients:
            if self._subspace is None:
                raise RuntimeError("this estimator has no subspace")
            volume = torch.as_tensor(volume)
            if volume.shape[-1] != self._subspace.rank:
                raise ValueError(
                    f"the basis has rank {self._subspace.rank}, got {volume.shape[-1]} coefficients"
                )
            return self._named(volume, known, project=False, uncertainty=uncertainty)
        if not self._unknown:
            values = self._estimate_arrays(volume, known)
            if not uncertainty:
                return values
            signals = torch.as_tensor(volume)
            return values, self._spread(
                signals.reshape(-1, signals.shape[-1]), known, values
            )
        return self._named(volume, known, project=True, uncertainty=uncertainty)

    def _named(
        self,
        volume: Any,
        known: Mapping[str, Any] | None,
        *,
        project: bool,
        uncertainty: bool = False,
    ) -> Any:
        """Fill in the maps, from contrasts or from coefficients."""
        if not self.fitted:
            raise RuntimeError("an estimator must be fitted before it maps")
        signals = torch.as_tensor(volume)
        # Where the maps belong is where the volume is, not where the method
        # happens to have been fitted.
        home = signals.device
        shape = signals.shape[:-1]
        voxels = int(torch.tensor(shape).prod()) if shape else 1
        signals = signals.reshape(voxels, signals.shape[-1])
        columns = _known_matrix(known, self._known, voxels)
        seen = signals
        if project and self._subspace is not None:
            seen = self._subspace.project(signals)
        values = self._estimate_arrays(seen, columns)

        def laid_out(matrix: torch.Tensor) -> dict[str, torch.Tensor]:
            return {
                name: matrix[..., column].reshape(shape).to(home)
                for column, name in enumerate(self._unknown)
            }

        maps = laid_out(values) | {
            name: value.reshape(shape).to(home)
            for name, value in self._extra_maps(signals, values).items()
        }
        if not uncertainty:
            return maps
        return maps, laid_out(self._spread(seen, columns, values, measured=signals))

    def _spread(
        self,
        signals: torch.Tensor,
        known: torch.Tensor | None,
        values: torch.Tensor,
        *,
        measured: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The standard deviations, with the noise the fit was told about."""
        spread = self._uncertainty_arrays(
            signals, known, values, measured=signals if measured is None else measured
        )
        if spread is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not state an uncertainty. A method "
                f"whose answer is a grid point moves in steps rather than "
                f"smoothly, so propagating the noise through it gives zero "
                f"rather than an error bar; PERK does state one, and "
                f"blochsim.optim.crlb bounds what any unbiased method could "
                f"reach on this sequence."
            )
        return spread

    # -- what a subclass supplies ----------------------------------------

    @abstractmethod
    def _fit_arrays(
        self,
        signals: torch.Tensor,
        parameters: torch.Tensor,
        known: torch.Tensor | None,
        *,
        noise_std: float | torch.Tensor,
    ) -> None:
        """Fit to plain tensors."""
        raise NotImplementedError

    @abstractmethod
    def _estimate_arrays(
        self, signals: torch.Tensor, known: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Estimate ``(..., unknowns)`` from plain tensors."""
        raise NotImplementedError

    def _extra_maps(
        self, measured: torch.Tensor, values: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Maps a method answers for besides the properties it was asked for."""
        return {}

    def _uncertainty_arrays(
        self,
        signals: torch.Tensor,
        known: torch.Tensor | None,
        values: torch.Tensor,
        *,
        measured: torch.Tensor,
    ) -> torch.Tensor | None:
        """One standard deviation per unknown, or ``None`` where there is none.

        ``signals`` are as :meth:`_estimate_arrays` saw them -- projected into
        the basis where there is one -- and ``values`` is what it answered, so
        a method that linearizes about its own estimate has it to hand.
        ``measured`` is the measurement before any basis was applied, which is
        the domain the noise is independent in and carries whether the data is
        complex at all.
        """
        return None


# %% private module subroutines


def _draw(
    name: str, spec: Any, samples: int, generator: torch.Generator
) -> torch.Tensor:
    """One property's training values: a range to draw over, or values given."""
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        low, high = (float(value) for value in spec)
        if not high > low:
            raise ValueError(f"{name}: the range {spec} is not increasing")
        return low + (high - low) * torch.rand(samples, generator=generator)
    values = torch.as_tensor(spec, dtype=torch.float32).reshape(-1)
    if values.numel() == 1:
        return values.expand(samples).clone()
    if values.numel() != samples:
        raise ValueError(
            f"{name}: {values.numel()} values for {samples} training samples"
        )
    return values


def _known_matrix(
    given: Mapping[str, Any] | None,
    names: Mapping[str, Any],
    voxels: int,
) -> torch.Tensor | None:
    """The measured maps as ``(voxels, known)``, in the estimator's own order."""
    if not names:
        return None
    if given is None:
        raise ValueError(f"this estimator needs {sorted(names)} measured")
    if isinstance(given, torch.Tensor):
        return given
    columns = []
    for name in names:
        if name not in given:
            raise ValueError(f"{name} was not given")
        value = torch.as_tensor(given[name], dtype=torch.float32).reshape(-1)
        if value.numel() == 1:
            value = value.expand(voxels)
        elif value.numel() != voxels:
            raise ValueError(f"{name}: {value.numel()} values for {voxels} voxels")
        columns.append(value)
    return torch.stack(columns, dim=-1)
