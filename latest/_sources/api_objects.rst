:orphan:

API object index
================

The stub page of every documented object. The API pages carry the same
object lists as tables, each entry linking the stub this page writes;
writing them here keeps them out of the toctree the sidebar is built
from.

.. currentmodule:: blochsim.estimators

.. autosummary::
   :toctree: generated
   :nosignatures:

   DictionaryMatcher
   LookupTable
   PERK

.. currentmodule:: blochsim

.. autosummary::
   :toctree: generated
   :nosignatures:

   Simulator
   simulate
   ModelOperator
   Subspace
   cuda_available

.. currentmodule:: blochsim.optim

.. autosummary::
   :toctree: generated
   :nosignatures:

   Bounded
   SequenceDesign
   crlb

.. currentmodule:: blochsim.sequence

.. autosummary::
   :toctree: generated
   :nosignatures:

   SequenceModule
   Excitation
   Refocusing
   Inversion
   Saturation
   SampledPulse
   AdcSample
   Delay
   DephasingGradient
   Spoil
   bSSFPSample
   FISPSample
   PSIFSample
   SPGRSample
   FSESample
   rf_definition
   ShimDefinition
   compose_spinor
   SequenceDescription
   read_mrd_description
   SequenceEvent
   RfDefinition
   RfShape
   TissueProperties
   ideal_rf_definition
   integrate_slice_profile
   ExactSliceProfile
   arrange_operators
   combine_operators
   register_operator
   operator
   operator_names
   EpgEngine
   SimulationResult
   pack_description
   simulate_subspace
   execution_device

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/enum.rst

   EventType
   RfUse
   RfMode
   AdcRole
   EventAction

.. currentmodule:: blochsim

.. autosummary::
   :toctree: generated
   :nosignatures:

   simulators.bSSFPSimulator
   simulators.SPGRSimulator
   simulators.MP2RAGESimulator
   simulators.InversionRecoverySimulator
   simulators.MultiEchoSimulator
   simulators.DoubleAngleSimulator
   simulators.SpinEchoSimulator
   simulators.LookLockerSimulator
   simulators.MOLLISimulator
   simulators.IRbSSFPSimulator
   simulators.HSFPSimulator
   simulators.MultiGradientEchoSimulator
   simulators.IRMultiGradientEchoSimulator
   simulators.DiffusionSimulator
   simulators.LorentzianSimulator
   simulators.ASLSimulator
   simulators.FSESimulator
   simulators.HyperechoSimulator
   simulators.StimulatedEchoSimulator
   simulators.MPRAGESimulator
   simulators.MPnRAGESimulator
   simulators.MRFSimulator
   simulators.FLASHSimulator
   simulators.TrueFISPSimulator
   simulators.fmSSFPSimulator
   simulators.CESTSimulator

.. currentmodule:: blochsim.trains

.. autosummary::
   :toctree: generated
   :nosignatures:

   prescribed_flips
   effective_te
   busse_flips
   busse_centre_echo

