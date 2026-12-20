

.. _sphx_glr_generated_autoexamples_03-sequence-optimization:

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


.. toctree::
   :hidden:

   /generated/autoexamples/03-sequence-optimization/01-echo-train-design
   /generated/autoexamples/03-sequence-optimization/02-joint-relaxometry
   /generated/autoexamples/03-sequence-optimization/03-rf-pulse-design
   /generated/autoexamples/03-sequence-optimization/04-prescribed-trains

