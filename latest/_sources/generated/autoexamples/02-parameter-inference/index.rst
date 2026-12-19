

.. _sphx_glr_generated_autoexamples_02-parameter-inference:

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


.. toctree::
   :hidden:

   /generated/autoexamples/02-parameter-inference/01-dictionary-matching
   /generated/autoexamples/02-parameter-inference/02-lookup-table
   /generated/autoexamples/02-parameter-inference/03-nonlinear-least-squares
   /generated/autoexamples/02-parameter-inference/04-perk

