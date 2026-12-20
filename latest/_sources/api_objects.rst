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

.. currentmodule:: blochsim.magnetization

.. autosummary::
   :toctree: generated
   :nosignatures:

   EPGMagnetization

.. currentmodule:: blochsim

.. autosummary::
   :toctree: generated
   :nosignatures:

   SignalModel
   EventHandlers
   ModelOperator
   Subspace
   cuda_available

.. currentmodule:: blochsim.operators

.. autosummary::
   :toctree: generated
   :nosignatures:

   Operator
   SequenceOperator
   Excitation
   CrushedRefocusing
   Refocusing
   IdealInversion
   OffResonancePulse
   SampledRFPulse
   Sample
   Wait
   ShiftOrder
   SpoilTransverse
   SampleThenWait
   SampleThenShift
   ShiftThenSample
   SampleThenSpoil
   SampleEchoCenter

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
   EpgEngine
   ReadoutModulation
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

.. currentmodule:: blochsim.simulators

.. autosummary::
   :toctree: generated
   :nosignatures:

   asl_sim
   bssfp_sim
   bssfp_train_sim
   cest_sim
   diffusion_sim
   double_angle_sim
   fmssfp_sim
   fse_sim
   hsfp_sim
   hyperecho_sim
   inversion_recovery_sim
   irbssfp_sim
   look_locker_sim
   lorentzian_sim
   molli_sim
   mp2rage_sim
   mp2rage_train_sim
   mprage_sim
   mrf_sim
   multi_echo_sim
   multi_gradient_echo_sim
   spgr_sim
   spgr_train_sim
   spin_echo_sim
   stimulated_echo_sim
   mpnrage_sim

.. currentmodule:: blochsim

.. autosummary::
   :toctree: generated
   :nosignatures:

   models.SPGRModel
   models.SPGRTrainModel
   models.MultiGradientEchoModel
   models.bSSFPModel
   models.bSSFPTrainModel
   models.fmSSFPModel
   models.HSFPModel
   models.IRbSSFPModel
   models.SpinEchoModel
   models.MultiEchoModel
   models.FSEModel
   models.HyperechoModel
   models.StimulatedEchoModel
   models.MPRAGEModel
   models.MP2RAGEModel
   models.MP2RAGETrainModel
   models.InversionRecoveryModel
   models.LookLockerModel
   models.MOLLIModel
   models.DoubleAngleModel
   models.MRFModel
   models.ASLModel
   models.DiffusionModel
   models.CESTModel
   models.LorentzianModel

.. currentmodule:: blochsim.trains

.. autosummary::
   :toctree: generated
   :nosignatures:

   prescribed_flips
   effective_te
   busse_flips
   busse_centre_echo

