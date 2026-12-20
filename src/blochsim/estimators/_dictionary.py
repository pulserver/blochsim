"""Memory-bounded matching against simulated signal dictionaries."""

from __future__ import annotations

__all__ = ["MatchResult", "DictionaryMatcher"]

from dataclasses import dataclass
from typing import Any

import torch

from .._execution import PER_VOXEL_CROSSOVER, per_voxel
from ._grouped import Grouping, best_of, correlate, match_in_groups
from ._lattice import Lattice
from ._mapping import Estimator


@dataclass(frozen=True)
class MatchResult:
    """Best dictionary atoms and their complex least-squares scales.

    Attributes
    ----------
    parameters : torch.Tensor or None
        ``(..., candidates, parameters)``; ``None`` if the dictionary has no
        parameter values.
    indices : torch.Tensor
        ``(..., candidates)`` atom indices into the fitted dictionary.
    scores : torch.Tensor
        ``(..., candidates)`` normalized inner products the search maximized.
    scales : torch.Tensor
        ``(..., candidates)`` complex least-squares amplitude of the atom in
        the measurement (proton density and receive phase).
    densities : torch.Tensor
        ``(..., candidates)`` proton density, equal to ``scales.abs()``.
    """

    parameters: torch.Tensor | None
    indices: torch.Tensor
    scores: torch.Tensor
    scales: torch.Tensor
    densities: torch.Tensor


class DictionaryMatcher(Estimator):
    """Match signals to dictionary atoms by normalized complex inner product.

    Parameters
    ----------
    acquisition : SignalModel, default=None
        The sequence being inverted, with every non-estimated property fixed.
        Omit to give ``dictionary`` or signals to :meth:`fit`.
    dictionary : torch.Tensor, default=None
        Atoms ``(n_atoms, n_contrasts)``, real or complex.
    parameters : torch.Tensor, default=None
        Parameter values ``(n_atoms, n_parameters)`` of the atoms. Without
        them a call returns atom indices.
    query_chunk_size : int, default=4096
        Measured signals compared at once.
    dictionary_chunk_size : int, default=16384
        Atoms compared at once.
    top_k : int, default=1
        Number of candidates retained by :meth:`match`; the first is the best match.
    groups : int, default=None
        Cluster the dictionary into this many groups and score their
        representatives first [1]_. See ``grouping``.
    prune : float, default=5e-3
        Consider groups whose representative score is within this fraction of the
        best group score. Larger values reduce the risk of excluding a match.
    coarse : int, default=None
        Lattice search step: score every ``coarse``-th value per parameter, then the
        neighbourhood of the winner. Needs ``parameters``; not with ``groups``.
    refine : bool, default=True
        With ``coarse``, search around the coarse winner; ``False`` returns the
        coarse lattice's best atoms. May be set between calls.
    **training
        Training arguments as accepted by fit; omit to train later.

    Attributes
    ----------
    unknown, known : tuple of str
        Estimated and independently measured parameter names.
    subspace : Subspace or None
        Temporal basis used for matching.
    grouping, lattice : object or None
        Optional grouped or coarse-lattice search structure.
    trained : bool
        Whether a dictionary is available.

    Notes
    -----
    The coarse-to-fine search is approximate: it assumes the strongest match
    lies in the neighbourhood of the highest-scoring coarse atom on a regular
    parameter grid. For example, on a 3% logarithmic (T1, T2) grid of 37,000 atoms,
    a stride of 3 evaluates approximately 4,200 coarse candidates and 49 local
    candidates per voxel.

    A subspace rank supplied to :meth:`fit` compresses the dictionary to
    shape ``(atoms, rank)`` before grouping. The estimator also returns an
    ``M0`` map, derived from the match scores and the norms of the selected atoms.
    The ``execution`` argument to the estimator call controls device placement and
    streaming of the measured volume.

    References
    ----------
    .. [1] Cauley, S. F., Setsompop, K., Ma, D., et al., "Fast group matching
       for MR fingerprinting reconstruction", Magnetic Resonance in Medicine
       74.2 (2015), pp. 523-528. https://doi.org/10.1002/mrm.25439

    Examples
    --------
    >>> import torch
    >>> from blochsim.estimators import DictionaryMatcher
    >>> from blochsim.models import FSEModel
    >>> sequence = FSEModel(flip=[150.0] * 8, ESP=10.0)
    >>> matcher = DictionaryMatcher(sequence).fit(
    ...     T2=torch.linspace(20.0, 200.0, 91), T1=1000.0, M0=1.0
    ... )
    >>> measured = sequence(T1=1000.0, T2=torch.tensor([60.0, 120.0]), M0=1.0)
    >>> matcher(measured)["T2"]
    tensor([ 60., 120.])
    """

    def __init__(
        self,
        acquisition: Any = None,
        *,
        dictionary: torch.Tensor | None = None,
        parameters: torch.Tensor | None = None,
        query_chunk_size: int = 4096,
        dictionary_chunk_size: int = 16384,
        top_k: int = 1,
        groups: int | None = None,
        prune: float = 5e-3,
        coarse: int | None = None,
        refine: bool = True,
        **training: Any,
    ) -> None:
        super().__init__(acquisition)
        if query_chunk_size < 1 or dictionary_chunk_size < 1:
            raise ValueError("chunk sizes must be positive")
        if top_k < 1:
            raise ValueError("top_k must be at least one")
        if groups is not None and groups < 1:
            raise ValueError(f"groups must be positive, got {groups}")
        if not 0.0 <= prune < 1.0:
            raise ValueError(f"prune must be in [0, 1), got {prune}")
        if coarse is not None and coarse < 1:
            raise ValueError(f"coarse must be positive, got {coarse}")
        if coarse is not None and groups is not None:
            raise ValueError("search by groups or by a coarse lattice, not both")
        self.query_chunk_size = int(query_chunk_size)
        self.dictionary_chunk_size = int(dictionary_chunk_size)
        self.top_k = int(top_k)
        self.groups = None if groups is None else int(groups)
        self.prune = float(prune)
        self.coarse = None if coarse is None else int(coarse)
        self.refine = bool(refine)
        self._grouping: Grouping | None = None
        self._lattice: Lattice | None = None
        self.register_buffer("dictionary", torch.empty(0))
        self.register_buffer("normalized_dictionary", torch.empty(0))
        self.register_buffer("dictionary_power", torch.empty(0))
        self.register_buffer("parameter_values", torch.empty(0))
        # Copies of the dictionary, one per device a match has reached.
        self._replicas: dict[str, DictionaryMatcher] = {}
        if dictionary is not None:
            self._adopt(dictionary, parameters)
        if training:
            if dictionary is not None:
                raise ValueError("give a dictionary or training arguments, not both")
            self.fit(parameters=parameters, **training)

    @property
    def fitted(self) -> bool:
        """Whether the matcher holds a dictionary."""
        return self.dictionary.numel() != 0

    @property
    def grouping(self) -> Grouping | None:
        """Dictionary clustering, or ``None`` without grouping.

        The clustering's ``condition`` reports the condition number of its
        representatives; ``compression`` describes the reduction in the length
        of the inner products for the within-group search.
        """
        return self._grouping

    @property
    def lattice(self) -> Lattice | None:
        """Parameter-grid index of the dictionary atoms, or ``None`` without a coarse search."""
        return self._lattice

    def _apply(self, *args: Any, **kwargs: Any) -> DictionaryMatcher:
        """Keep the grouping beside the dictionary when the module moves.

        The clusters are ordinary attributes rather than buffers, because a
        grouping is ragged: each group keeps a basis of its own length.
        """
        moved = super()._apply(*args, **kwargs)
        if moved._grouping is not None:
            moved._grouping = moved._grouping.to(moved.dictionary.device)
        if moved._lattice is not None:
            moved._lattice = moved._lattice.to(moved.dictionary.device)
        return moved

    def _fit_arrays(
        self,
        signals: torch.Tensor,
        parameters: torch.Tensor,
        known: torch.Tensor | None = None,
        *,
        noise_std: float | torch.Tensor = 0.0,
    ) -> DictionaryMatcher:
        """Adopt simulated signals as the dictionary to match against.

        Parameters
        ----------
        signals : torch.Tensor
            ``(samples, contrasts)`` -- the atoms.
        parameters : torch.Tensor
            ``(samples, parameters)`` -- what each atom stands for.
        known : torch.Tensor, default=None
            Not supported. A dictionary spans one grid of parameters, and a
            property measured per voxel would need a different sub-dictionary
            for every voxel. Estimate it instead, or use a method that takes
            it as a feature.
        noise_std : float or torch.Tensor, default=0.0
            Accepted and unused. A matched estimate comes from a normalized
            inner product, which noise on the atoms would only degrade -- the
            dictionary is the clean model the measurement is compared to.

        Returns
        -------
        DictionaryMatcher
            This matcher, holding the dictionary.

        Raises
        ------
        ValueError
            If ``known`` is given.
        """
        del noise_std
        if known is not None:
            raise ValueError(
                "a dictionary match cannot take a separately measured "
                "property; estimate it as an unknown instead"
            )
        self._adopt(signals, parameters)
        return self

    def _estimate_arrays(
        self, signals: torch.Tensor, known: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return best parameter values, or indices if none were supplied."""
        if known is not None:
            raise ValueError(
                "a dictionary match cannot take a separately measured property"
            )
        result = self.match(signals)
        if result.parameters is None:
            return result.indices[..., 0]
        if not self._unknown:
            # Fitted from bare arrays, so the columns are the caller's and an
            # unnamed one appended to them would be a surprise.
            return result.parameters[..., 0, :]
        return torch.cat(
            (result.parameters[..., 0, :], result.densities[..., :1]), dim=-1
        )

    def _extra_maps(
        self, measured: torch.Tensor, values: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The proton density, which the match worked out on its way."""
        if values.shape[-1] <= len(self._unknown):
            return {}
        return {"M0": values[..., len(self._unknown)]}

    def _placed(self, signals: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
        """Match under the execution policy, or ``None`` if none applies.

        Every voxel is matched against the same dictionary, so a volume too
        large for a card is streamed through it and two cards halve it. The
        dictionary crosses once per device; the volume is what moves.
        """
        atoms, contrasts = self.dictionary.shape
        outcome = per_voxel(
            [signals],
            bytes_per_voxel=contrasts * 8 + self.dictionary_chunk_size * 4,
            work=int(signals.shape[0]) * atoms * contrasts,
            crossover=PER_VOXEL_CROSSOVER,
            body=lambda chunk, device: self._beside(device)._match_here(chunk[0]),
        )
        return outcome

    def _beside(self, device: torch.device) -> DictionaryMatcher:
        """This matcher with its dictionary on ``device``."""
        key = str(device)
        replica = self._replicas.get(key)
        if replica is None:
            if self.dictionary.device == device:
                replica = self
            else:
                replica = DictionaryMatcher(
                    query_chunk_size=self.query_chunk_size,
                    dictionary_chunk_size=self.dictionary_chunk_size,
                    top_k=self.top_k,
                    groups=self.groups,
                    prune=self.prune,
                    coarse=self.coarse,
                    refine=self.refine,
                )
                # Clustering is a property of the dictionary, not of where it
                # sits, so the replica moves it rather than repeating it.
                if self._grouping is not None:
                    replica._grouping = self._grouping.to(device)
                if self._lattice is not None:
                    replica._lattice = self._lattice.to(device)
                replica.dictionary = self.dictionary.to(device)
                replica.normalized_dictionary = self.normalized_dictionary.to(device)
                replica.dictionary_power = self.dictionary_power.to(device)
                replica.parameter_values = self.parameter_values.to(device)
            self._replicas[key] = replica
        return replica

    def _adopt(self, dictionary: torch.Tensor, parameters: torch.Tensor | None) -> None:
        """Keep these atoms, and what each of them stands for."""
        dictionary = torch.as_tensor(dictionary)
        if dictionary.ndim != 2 or dictionary.shape[0] < 1:
            raise ValueError("dictionary must have shape (atoms, contrasts)")
        if self.top_k > dictionary.shape[0]:
            raise ValueError("top_k must be between one and the atom count")
        if not torch.is_floating_point(dictionary) and not torch.is_complex(dictionary):
            dictionary = dictionary.to(torch.float32)
        norm = torch.linalg.vector_norm(dictionary, dim=-1).clamp_min(
            torch.finfo(dictionary.real.dtype).eps
        )
        self.dictionary = dictionary
        self.normalized_dictionary = dictionary / norm[:, None]
        self.dictionary_power = norm.square()
        self.parameter_values = _prepare_parameters(parameters, dictionary)
        self._grouping = (
            None
            if self.groups is None
            else Grouping.fit(dictionary, min(self.groups, dictionary.shape[0]))
        )
        if self.coarse is not None and self.parameter_values.numel() == 0:
            raise ValueError("a coarse-to-fine search needs the atoms' parameters")
        self._lattice = (
            None
            if self.coarse is None
            else Lattice.fit(self.parameter_values, self.coarse)
        )
        self._replicas = {}

    @torch.no_grad()
    def match(self, signals: torch.Tensor) -> MatchResult:
        """Find the best-matching atoms of each measured signal.

        Parameters
        ----------
        signals : torch.Tensor
            Measurements ``(..., contrasts)``.

        Returns
        -------
        MatchResult
            Candidate indices, scores and scales of shape ``(..., top_k)``;
            parameter values have one additional axis for the parameter columns.

        Raises
        ------
        RuntimeError
            If there is no dictionary.
        ValueError
            If the contrast count differs from the dictionary's.
        """
        if not self.fitted:
            raise RuntimeError("the matcher has no dictionary to match against")
        signals = torch.as_tensor(signals)
        if signals.shape[-1] != self.dictionary.shape[-1]:
            raise ValueError("signal and dictionary contrast counts differ")
        sample_shape = signals.shape[:-1]
        # Promoted, never narrowed: a complex measurement of a real-valued
        # model keeps both its parts, and correlate() reads them.
        signals = signals.reshape(-1, signals.shape[-1]).to(
            torch.promote_types(signals.dtype, self.dictionary.dtype)
        )
        placed = self._placed(signals)
        found = (
            placed
            if placed is not None
            else self._match_here(signals.to(self.dictionary.device))
        )
        return self._shaped(found, sample_shape)

    def _match_here(
        self, signals: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Match ``(voxels, contrasts)`` against the dictionary beside it.

        The indices, scores, scales and matched parameters come back flat
        along the voxel axis, which is the shape a chunk of a larger volume
        has to be in to be joined to the others.
        """
        signal_norm = torch.linalg.vector_norm(signals, dim=-1).clamp_min(
            torch.finfo(signals.real.dtype).eps
        )
        normalized_signals = signals / signal_norm[:, None]
        if self._lattice is not None:
            indices, scores = self._lattice.search(
                normalized_signals,
                self.normalized_dictionary,
                self.top_k,
                self.refine,
                self.query_chunk_size,
            )
            return (
                indices,
                scores,
                self._density(signal_norm, scores, indices),
                *self._scaled(signals, indices),
            )
        if self._grouping is not None:
            indices, scores = match_in_groups(
                normalized_signals, self._grouping, self.top_k, self.prune
            )
            return (
                indices,
                scores,
                self._density(signal_norm, scores, indices),
                *self._scaled(signals, indices),
            )

        fused = _best_on_card(
            normalized_signals, self.normalized_dictionary, self.top_k
        )
        if fused is not None:
            indices, scores = fused
            return (
                indices,
                scores,
                self._density(signal_norm, scores, indices),
                *self._scaled(signals, indices),
            )

        score_chunks = []
        index_chunks = []
        for query in normalized_signals.split(self.query_chunk_size):
            best_scores = torch.empty(
                (query.shape[0], 0), dtype=query.real.dtype, device=query.device
            )
            best_indices = torch.empty(
                (query.shape[0], 0), dtype=torch.int64, device=query.device
            )
            for start in range(0, self.dictionary.shape[0], self.dictionary_chunk_size):
                stop = min(start + self.dictionary_chunk_size, self.dictionary.shape[0])
                scores = correlate(query, self.normalized_dictionary[start:stop])
                local_count = min(self.top_k, scores.shape[-1])
                local_scores, local_indices = best_of(scores, local_count)
                local_indices += start
                candidates = torch.cat((best_scores, local_scores), dim=-1)
                candidate_indices = torch.cat((best_indices, local_indices), dim=-1)
                keep = min(self.top_k, candidates.shape[-1])
                best_scores, selection = best_of(candidates, keep)
                best_indices = torch.gather(candidate_indices, -1, selection)
            score_chunks.append(best_scores)
            index_chunks.append(best_indices)

        scores = torch.cat(score_chunks, dim=0)
        indices = torch.cat(index_chunks, dim=0)
        return (
            indices,
            scores,
            self._density(signal_norm, scores, indices),
            *self._scaled(signals, indices),
        )

    def _density(
        self,
        signal_norm: torch.Tensor,
        scores: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """The proton density, from the score and the atoms' own lengths.

        The search normalized both sides, so the score is a cosine and the
        sizes it divided out are the two norms. One of them is the
        measurement's and the other is stored per atom, which is a number each
        rather than a signal each -- so putting the scale back costs no atom.
        """
        lengths = self.dictionary_power[indices].sqrt()
        return signal_norm[:, None] * scores / lengths

    def _scaled(
        self, signals: torch.Tensor, indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The complex least-squares scale of each matched atom, and what it means.

        The score says which atom, in a normalization that threw the size of
        the signal away; this puts it back, which is the proton density.
        """
        atoms = self.dictionary[indices]
        scales = (
            torch.sum(atoms.conj() * signals[:, None, :], dim=-1)
            / self.dictionary_power[indices]
        )
        matched = (
            torch.empty(
                (*indices.shape, 0),
                dtype=self.parameter_values.dtype,
                device=indices.device,
            )
            if self.parameter_values.numel() == 0
            else self.parameter_values[indices]
        )
        return scales, matched

    def _shaped(
        self,
        found: tuple[torch.Tensor, ...],
        sample_shape: torch.Size,
    ) -> MatchResult:
        """One flat match, given the voxel shape it came from."""
        indices, scores, densities, scales, matched = found
        output_shape = (*sample_shape, self.top_k)
        return MatchResult(
            parameters=None
            if matched.shape[-1] == 0
            else matched.reshape(*output_shape, -1),
            indices=indices.reshape(output_shape),
            scores=scores.reshape(output_shape),
            scales=scales.reshape(output_shape),
            densities=densities.reshape(output_shape),
        )


# %% private module subroutines


def _best_on_card(
    signals: torch.Tensor, dictionary: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The exhaustive best match in one kernel on the card, or ``None`` where it does not apply.

    The kernel (``_match.cu``) scores every signal against every atom and keeps
    only the best, so the voxels-by-atoms scores are never stored: one launch
    per chunk instead of a matrix product, an absolute value and a reduction
    per chunk of atoms, each through memory. It takes one candidate, real
    single-precision atoms and float32 or complex64 signals on a card where
    the GPU kernels are installed; anything else is matched in tensors.
    """
    if (
        top_k != 1
        or signals.device.type != "cuda"
        or dictionary.device != signals.device
        or dictionary.dtype != torch.float32
        or signals.dtype not in (torch.float32, torch.complex64)
        or signals.ndim != 2
        or dictionary.ndim != 2
        or signals.shape[0] == 0
    ):
        return None
    from .. import _gpu_launch

    if not _gpu_launch.available():
        return None
    module = _gpu_launch._module("cuda")
    if not hasattr(module, "match_best"):
        return None
    is_complex = signals.is_complex()
    flat = (torch.view_as_real(signals) if is_complex else signals).contiguous()
    atoms = dictionary.contiguous()
    voxels, contrasts = int(signals.shape[0]), int(signals.shape[1])
    indices = torch.empty((voxels, 1), dtype=torch.int64, device=signals.device)
    scores = torch.empty((voxels, 1), dtype=torch.float32, device=signals.device)
    stream = torch.cuda.current_stream(signals.device)
    queued = module.match_best(
        flat.data_ptr(),
        atoms.data_ptr(),
        voxels,
        int(atoms.shape[0]),
        contrasts,
        is_complex,
        indices.data_ptr(),
        scores.data_ptr(),
        signals.device.index
        if signals.device.index is not None
        else torch.cuda.current_device(),
        stream.cuda_stream,
    )
    if not queued:
        return None
    return indices, scores


def _prepare_parameters(
    parameters: torch.Tensor | None,
    dictionary: torch.Tensor,
) -> torch.Tensor:
    if parameters is None:
        return torch.empty(0, dtype=torch.float32, device=dictionary.device)
    output = torch.as_tensor(
        parameters, dtype=dictionary.real.dtype, device=dictionary.device
    )
    if output.ndim == 1:
        output = output[:, None]
    if output.ndim != 2 or output.shape[0] != dictionary.shape[0]:
        raise ValueError("parameters must have shape (atoms, parameters)")
    return output
