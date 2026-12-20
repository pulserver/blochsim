:orphan:

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. thumbnail-parent-div-close

.. raw:: html

    </div>

Course
------

Learn to simulate sequences, construct event-based and analytical signal
models, inspect event descriptions, and extend the EPG operator library.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="BlochSim predicts MR signals from tissue properties and acquisition parameters. In this lesson, we use the built-in fast spin echo (FSE) model to compare echo trains across tissues, vary the refocusing angle and calculate the signal derivative with respect to T2.">

.. only:: html

  .. image:: /generated/autoexamples/01-framework/images/thumb/sphx_glr_01-first-simulation_thumb.png
    :alt:

  :doc:`/generated/autoexamples/01-framework/01-first-simulation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">1. Evaluating a signal model</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Lesson 1 introduced a built-in signal model. Here we construct a spin echo using the physical operators in blochsim.operators, then evaluate it as a signal model.">

.. only:: html

  .. image:: /generated/autoexamples/01-framework/images/thumb/sphx_glr_02-sequence-operators_thumb.png
    :alt:

  :doc:`/generated/autoexamples/01-framework/02-sequence-operators`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2. Physical operators</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="In Lesson 2, we built a minimal signal model using sequence operators. Built-in models use the same interface. Here we implement two models: a fast spin echo, compared with FSEModel, and a saturation recovery experiment, compared with its analytical signal equation.">

.. only:: html

  .. image:: /generated/autoexamples/01-framework/images/thumb/sphx_glr_03-custom-signal-model_thumb.png
    :alt:

  :doc:`/generated/autoexamples/01-framework/03-custom-signal-model`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3. Custom signal model</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Some MR signals can be calculated directly from an analytical expression, rather than by simulating individual sequence events. Such a signal model can still be evaluated, differentiated and used for parameter estimation or model-based reconstruction through the same interface. Here we implement the spin-echo equation used by SpinEchoModel.">

.. only:: html

  .. image:: /generated/autoexamples/01-framework/images/thumb/sphx_glr_04-closed-form-signal-model_thumb.png
    :alt:

  :doc:`/generated/autoexamples/01-framework/04-closed-form-signal-model`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">4. Closed-form signal model</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="MR contrast depends on more than T1 and T2. In this lesson, we use an inversion-prepared fingerprinting acquisition to examine transmit-field variation, slice profiles, exchange, magnetization transfer, off-resonance, inversion efficiency, diffusion and flow.">

.. only:: html

  .. image:: /generated/autoexamples/01-framework/images/thumb/sphx_glr_05-advanced-physics_thumb.png
    :alt:

  :doc:`/generated/autoexamples/01-framework/05-advanced-physics`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">5. Advanced physics</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="In Lesson 3, we generated sequence events from the acquisition parameters of a signal model. The same events can be imported from a Pulseq file or a sequence description exported by the scanner. This lesson demonstrates how to evaluate a signal model using imported event timings.">

.. only:: html

  .. image:: /generated/autoexamples/01-framework/images/thumb/sphx_glr_06-description-based-simulation_thumb.png
    :alt:

  :doc:`/generated/autoexamples/01-framework/06-description-based-simulation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">6. Description-based simulation</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="In Lessons 2 and 3, we constructed sequences with built-in operators. Here we implement two operators by composing existing ones: a T2 preparation and an idealized double-echo steady-state readout. Both can be used in custom signal models without modifying the simulation kernels.">

.. only:: html

  .. image:: /generated/autoexamples/01-framework/images/thumb/sphx_glr_07-custom-operator_thumb.png
    :alt:

  :doc:`/generated/autoexamples/01-framework/07-custom-operator`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">7. Custom operator</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Tours: parameter mapping
========================

Estimate tissue parameters from simulated MRI signals using dictionary
matching, lookup-table interpolation, nonlinear least squares and PERK.
Compare the accuracy and cost of these methods under specified models.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example estimates T1, T2 and proton density from synthetic magnetic resonance fingerprinting (MRF) signals using dictionary matching. It compares a full dictionary with temporal compression and dictionary clustering. Compression reduces the length of the inner products; clustering reduces the number of atoms compared.">

.. only:: html

  .. image:: /generated/autoexamples/02-parameter-inference/images/thumb/sphx_glr_01-dictionary-matching_thumb.png
    :alt:

  :doc:`/generated/autoexamples/02-parameter-inference/01-dictionary-matching`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Dictionary matching</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example estimates T1 from synthetic MP2RAGE measurements using a lookup table and dictionary matching. For a known protocol and fixed nuisance parameters, the combined signal is a scalar function of T1. A lookup table interpolates its monotonic branch, whereas dictionary matching searches a discrete grid. The comparison varies the number of grid points.">

.. only:: html

  .. image:: /generated/autoexamples/02-parameter-inference/images/thumb/sphx_glr_02-lookup-table_thumb.png
    :alt:

  :doc:`/generated/autoexamples/02-parameter-inference/02-lookup-table`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">MP2RAGE lookup table</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example estimates T2 from a synthetic multi-echo decay by nonlinear least squares and dictionary matching. A constant additive offset represents an imperfect baseline model. Although this is a useful simplified test of a nuisance parameter, it is not the exact Rician or noncentral-chi distribution of magnitude MRI noise. Ignoring the offset biases the decay fit; including it increases the size of the dictionary or adds a parameter to the nonlinear fit. BlochSim provides the model and its derivatives, while bartorch&#x27;s apps.mobafit performs the voxelwise fit.">

.. only:: html

  .. image:: /generated/autoexamples/02-parameter-inference/images/thumb/sphx_glr_03-nonlinear-least-squares_thumb.png
    :alt:

  :doc:`/generated/autoexamples/02-parameter-inference/03-nonlinear-least-squares`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">T2 mapping by nonlinear least squares</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Parameter estimation via regression with kernels (PERK) learns a mapping from simulated signals to tissue parameters. In this example we train on random draws from a prior, fit ridge regression in a random Fourier feature space, and compare the resulting T1, T2 and proton density maps with dictionary matching. Increasing the number of features trades computational cost for model capacity. The reported uncertainty is compared with a Cramér-Rao bound.">

.. only:: html

  .. image:: /generated/autoexamples/02-parameter-inference/images/thumb/sphx_glr_04-perk_thumb.png
    :alt:

  :doc:`/generated/autoexamples/02-parameter-inference/04-perk`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">PERK: kernel ridge regression</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Tours: sequence design
======================

Design refocusing trains, relaxometry flip angles and RF waveforms using
differentiable simulation or prescribed echo amplitudes. The examples
illustrate numerical objectives rather than scanner-validated protocols.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Variable refocusing flip angles can modify the modulation of k-space along a long fast spin-echo train. This example optimizes the flip-angle schedule using a simplified sharpness, contrast and RF-energy cost [Busse2008]_, then extends the parameterization to a segmented 3D protocol with shot-dependent TR and ETL. The result illustrates pulse-sequence optimization, not a scanner-validated protocol.">

.. only:: html

  .. image:: /generated/autoexamples/03-sequence-optimization/images/thumb/sphx_glr_01-echo-train-design_thumb.png
    :alt:

  :doc:`/generated/autoexamples/03-sequence-optimization/01-echo-train-design`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Echo train design for sharpness</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example selects flip angles for joint T1 and T2 estimation using a DESPOT-style protocol comprising spoiled gradient echo and balanced SSFP measurements [Teixeira2018]_. A Cramér-Rao bound derived from the joint signal Jacobian provides a local precision objective. The optimized protocol is then tested in a synthetic BrainWeb mapping experiment.">

.. only:: html

  .. image:: /generated/autoexamples/03-sequence-optimization/images/thumb/sphx_glr_02-joint-relaxometry_thumb.png
    :alt:

  :doc:`/generated/autoexamples/03-sequence-optimization/02-joint-relaxometry`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Joint relaxometry protocol design</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example uses gradient-based optimal control through a spinor simulation to design a slice-selective RF excitation [1]_. The objective is a transverse magnetization magnitude near one in the passband over transmit scalings from 0.8 to 1.2, and near zero in the stopband. The pulse is dimensionless until a physical duration and gradient are chosen.">

.. only:: html

  .. image:: /generated/autoexamples/03-sequence-optimization/images/thumb/sphx_glr_03-rf-pulse-design_thumb.png
    :alt:

  :doc:`/generated/autoexamples/03-sequence-optimization/03-rf-pulse-design`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">RF pulse design by optimal control</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example designs variable refocusing flip angles for long fast spin-echo trains by prescribing the echo amplitudes and inverting the extended phase graph. Unlike gradient descent in 01-echo-train-design, it solves the scalar refocusing-angle problem one echo at a time. It then illustrates a Busse-type train and selects the central echo for a target contrast-equivalent echo time.">

.. only:: html

  .. image:: /generated/autoexamples/03-sequence-optimization/images/thumb/sphx_glr_04-prescribed-trains_thumb.png
    :alt:

  :doc:`/generated/autoexamples/03-sequence-optimization/04-prescribed-trains`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Refocusing trains by prescription</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Tours: model-based reconstruction
=================================

Reconstruct undersampled radial multi-echo data using linear temporal
subspaces and nonlinear signal models. Compare with conventional gridding
and post-reconstruction parameter fitting.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example compares gridding, per-echo iterative reconstruction and linear subspace reconstruction of synthetic undersampled radial multi-echo data. A conventional reconstruction estimates an image for every echo before fitting T2. By representing the signal evolution in a low-rank basis, subspace reconstruction instead estimates fewer coefficient images from all echoes jointly. This reduces the dimension of the inverse problem without imposing a nonlinear tissue model in the reconstruction.">

.. only:: html

  .. image:: /generated/autoexamples/04-model-based-imaging/images/thumb/sphx_glr_01-linear-subspace_thumb.png
    :alt:

  :doc:`/generated/autoexamples/04-model-based-imaging/01-linear-subspace`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Subspace reconstruction</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example reconstructs T2 directly from undersampled radial k-space and compares the result with gridding followed by dictionary matching.">

.. only:: html

  .. image:: /generated/autoexamples/04-model-based-imaging/images/thumb/sphx_glr_02-nonlinear-inversion_thumb.png
    :alt:

  :doc:`/generated/autoexamples/04-model-based-imaging/02-nonlinear-inversion`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Nonlinear inversion from k-space</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Tours: synthetic data
=====================

Construct a reference MR fingerprinting image series and undersampled
encoding, with known tissue composition and assumed relaxation parameters.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example generates synthetic training data for MR fingerprinting: undersampled image series from an idealized encoding model, a reference image series, and tissue fraction and parameter maps.">

.. only:: html

  .. image:: /generated/autoexamples/05-misc/images/thumb/sphx_glr_01-synthetic-data_thumb.png
    :alt:

  :doc:`/generated/autoexamples/05-misc/01-synthetic-data`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Synthetic fingerprint</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Tours: built-in models
======================

Explore signal models for relaxometry, steady-state and refocused sequences,
water-fat imaging, diffusion, perfusion and chemical exchange.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example covers inversion recovery, Look-Locker, MOLLI, MPRAGE, MPnRAGE and IR-bSSFP for T1 mapping, followed by double-angle B1 mapping. We compare the analytical Look-Locker and IR-bSSFP expressions with spoiled and balanced event-based signal models, respectively.">

.. only:: html

  .. image:: /generated/autoexamples/06-sequences/images/thumb/sphx_glr_01-t1-mapping_thumb.png
    :alt:

  :doc:`/generated/autoexamples/06-sequences/01-t1-mapping`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">T1 and B1 mapping sequences</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example compares analytical spoiled and balanced steady states with transient gradient-echo trains. It also examines frequency-modulated SSFP, hybrid-state free precession, hyperechoes and stimulated echoes.">

.. only:: html

  .. image:: /generated/autoexamples/06-sequences/images/thumb/sphx_glr_02-steady-states-and-echo-trains_thumb.png
    :alt:

  :doc:`/generated/autoexamples/06-sequences/02-steady-states-and-echo-trains`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Steady states and echo trains</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example covers water–fat interference in multi-echo gradient echoes, Gaussian diffusion, the arterial spin labelling difference signal, and CEST. We also examine fat suppression by inversion recovery and compare a Bloch–McConnell Z-spectrum with a Lorentzian approximation.">

.. only:: html

  .. image:: /generated/autoexamples/06-sequences/images/thumb/sphx_glr_03-water-fat-diffusion-perfusion-exchange_thumb.png
    :alt:

  :doc:`/generated/autoexamples/06-sequences/03-water-fat-diffusion-perfusion-exchange`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Water-fat, diffusion, perfusion and exchange</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:
   :includehidden:


   /generated/autoexamples/01-framework/index.rst
   /generated/autoexamples/02-parameter-inference/index.rst
   /generated/autoexamples/03-sequence-optimization/index.rst
   /generated/autoexamples/04-model-based-imaging/index.rst
   /generated/autoexamples/05-misc/index.rst
   /generated/autoexamples/06-sequences/index.rst


.. only:: html

  .. container:: sphx-glr-footer sphx-glr-footer-gallery

    .. container:: sphx-glr-download sphx-glr-download-python

      :download:`Download all examples in Python source code: autoexamples_python.zip </generated/autoexamples/autoexamples_python.zip>`

    .. container:: sphx-glr-download sphx-glr-download-jupyter

      :download:`Download all examples in Jupyter notebooks: autoexamples_jupyter.zip </generated/autoexamples/autoexamples_jupyter.zip>`


.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
