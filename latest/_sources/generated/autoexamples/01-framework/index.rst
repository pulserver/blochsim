

.. _sphx_glr_generated_autoexamples_01-framework:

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


.. toctree::
   :hidden:

   /generated/autoexamples/01-framework/01-first-simulation
   /generated/autoexamples/01-framework/02-sequence-operators
   /generated/autoexamples/01-framework/03-custom-signal-model
   /generated/autoexamples/01-framework/04-closed-form-signal-model
   /generated/autoexamples/01-framework/05-advanced-physics
   /generated/autoexamples/01-framework/06-description-based-simulation
   /generated/autoexamples/01-framework/07-custom-operator

