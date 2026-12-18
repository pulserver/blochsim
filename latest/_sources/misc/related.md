# Related Projects

MR simulation packages differ in the physical models they implement and their intended outputs:

- **Image-formation simulation** propagates the magnetization of spatially distributed isochromats or phase distributions to generate spatially encoded MR data. Examples include JEMRIS [^1], MRiLab [^2], KomaMRI.jl [^3], CMRsim [^4] and MRzero-Core [^5].
- **Voxel-wise signal simulation** predicts the magnetization evolution for a local tissue model under a sequence's RF and dephasing events. It is often used for dictionary generation, parameter fitting, Cramér–Rao analysis and model-based reconstruction. Examples include sycomore [^6], epgpy [^7], EpyG [^8], mri-sim-py [^9], snapMRF [^10] and BlochSim. BlochSimulators.jl [^11] supports isochromat and EPG simulation.

BlochSim focuses on voxel-wise simulation and derivatives of the signal with respect to tissue and sequence parameters. It does not model arbitrary spatial gradient waveforms or scanner encoding directly (see {doc}`../developer-guide/internals/kernels`). Encoding libraries can be composed with BlochSim's signal-model operator.

## The landscape

The following snapshot reflects project documentation as of August 2026. A dash indicates a feature not reported in this comparison. Packages emphasize different modelling requirements, so the columns are not a ranking.

| Project | Model | Implementation | Hardware | Derivatives | Sequence input |
| --- | --- | --- | --- | --- | --- |
| [JEMRIS](https://www.jemris.org) | Isochromat, ODE solver (CVODE) | C++, MPI | CPU clusters; a GPU port published in 2025 [^12] | -- | XML, GUI |
| [MRiLab](https://leoliuf.github.io/MRiLab/) | Discrete spin, multi-pool exchange tissue model | MATLAB front end, C++/CUDA kernels | CPU threads, CUDA | -- | GUI |
| [KomaMRI.jl](https://github.com/JuliaHealth/KomaMRI.jl) | Isochromat, operator splitting and Magnus expansions | Julia | CPU threads, CUDA, AMDGPU, Metal, oneAPI | -- | Pulseq `.seq`, Julia, GUI |
| [CMRsim](https://gitlab.ethz.ch/ibt-cmr/mri_simulation/cmrsim) | Isochromat, and analytic signal models | Python, TensorFlow 2 | CPU, GPU | -- | Python |
| [MRzero-Core](https://github.com/MRsources/MRzero-Core) | Phase distribution graphs, and Bloch | Python, PyTorch, Rust core | CPU, CUDA | Automatic, reverse mode | Pulseq `.seq`, PyPulseq |
| [BlochSimulators.jl](https://github.com/MagneticResonanceImaging/BlochSimulators.jl) | Isochromat *and* EPG | Julia | CPU threads, distributed, CUDA | Finite differences, in MR-STAT [^11] | Julia |
| [sycomore](https://github.com/lamyj/sycomore) | Bloch, and EPG: regular, discrete, discrete 3D | C++ core, Python bindings | One CPU core | -- | Python |
| [epgpy](https://github.com/py-baudin/epgpy) | EPG, with 3D gradients and multi-compartment exchange | Python, NumPy or CuPy | CPU, CUDA through CuPy | Analytic, first and second order | Python |
| [EpyG](https://github.com/brennerd11/EpyG) | EPG | Python | CPU | -- | Python |
| [mri-sim-py](https://github.com/utcsilab/mri-sim-py.epg) | EPG | Python, PyTorch | CPU, CUDA | Automatic, reverse mode | Python |
| [snapMRF](https://github.com/dongwang881107/snapMRF) | EPG, with matching | CUDA C | CUDA | -- | Command line |
| **BlochSim** | EPG, and closed forms | Python, PyTorch, C++ and CUDA kernels | CPU threads, CUDA, several cards | Automatic: forward, reverse, and forward over reverse | Python, or a description |

## Choosing a simulator

Choose the model according to the intended experiment and required physics. For predicting spatially encoded raw data from explicit gradient waveforms, an image-formation simulator is appropriate. For voxel-wise parameter mapping or protocol optimization, an EPG or analytical model may offer more efficient evaluation and differentiation. For an isolated steady state with a valid analytical signal expression, a closed-form model is usually sufficient.

See the repository's `benchmarks/` directory for specific comparisons against independent implementations, including accuracy and workload assumptions. For analytical models in BlochSim, see {doc}`../api/simulators`.

## References

[^1]: Stöcker, T., Vahedipour, K., Pflugfelder, D., Shah, N. J., "High-
    performance computing MRI simulations", Magnetic Resonance in Medicine
    (2010). https://doi.org/10.1002/mrm.22406

[^2]: Liu, F., Velikina, J. V., Block, W. F., Kijowski, R., Samsonov, A. A.,
    "Fast realistic MRI simulations based on generalized multi-pool exchange
    tissue model", IEEE Transactions on Medical Imaging (2017).
    https://doi.org/10.1109/TMI.2016.2620961

[^3]: Castillo-Passi, C., Coronado, R., Varela-Mattatall, G., Alberola-López,
    C., Botnar, R., Irarrazaval, P., "KomaMRI.jl: An open-source framework for
    general MRI simulations with GPU acceleration", Magnetic Resonance in
    Medicine (2023). https://doi.org/10.1002/mrm.29635

[^4]: Weine, J., McGrath, C., Dirix, P., Stoeck, C. T., Kozerke, S., "CMRsim
    -- A python package for cardiovascular MR simulations incorporating
    complex motion and flow", Magnetic Resonance in Medicine (2024).
    https://doi.org/10.1002/mrm.30010

[^5]: Endres, J., Weinmüller, S., Dang, H. N., Zaiss, M., "Phase distribution
    graphs for fast, differentiable, and spatially encoded Bloch simulations
    of arbitrary MRI sequences", Magnetic Resonance in Medicine 92.3 (2024),
    pp. 1189-1204. https://doi.org/10.1002/mrm.30055

[^6]: Lamy, J., "sycomore: an MRI simulation toolkit".
    https://github.com/lamyj/sycomore

[^7]: Baudin, P., "epgpy: EPG simulations in Python".
    https://github.com/py-baudin/epgpy

[^8]: Brenner, D., "EpyG: extended phase graphs in Python".
    https://github.com/brennerd11/EpyG

[^9]: "mri-sim-py.epg: a GPU-accelerated extended phase graph algorithm for
    differentiable optimization and learning".
    https://github.com/utcsilab/mri-sim-py.epg

[^10]: Wang, D., Ostenson, J., Smith, D. S., "snapMRF: GPU-accelerated
    magnetic resonance fingerprinting dictionary generation and matching using
    extended phase graphs", Magnetic Resonance Imaging 66 (2020), pp. 248-256.
    https://doi.org/10.1016/j.mri.2019.11.015

[^11]: van der Heide, O., Sbrizzi, A., Bruijnen, T., van den Berg, C. A. T.,
    "GPU-accelerated Bloch simulations and MR-STAT reconstructions using the
    Julia programming language", Magnetic Resonance in Medicine (2024).
    https://doi.org/10.1002/mrm.30074

[^12]: "GPU-accelerated JEMRIS for extensive MRI simulations", Magnetic
    Resonance Materials in Physics, Biology and Medicine (2025).
    https://doi.org/10.1007/s10334-025-01281-z
