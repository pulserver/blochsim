{{ name | escape | underline}}

.. currentmodule:: {{ module }}

{% set own = methods | reject("in", inherited_from_torch) | reject("eq", "__init__") | list -%}
.. autoclass:: {{ objname }}
   :members: {{ own | join(", ") }}
   :special-members: __call__, __matmul__

{% if fullname not in ("blochsim.SignalModel", "blochsim.EPGModel", "blochsim.ClosedFormModel") %}
.. _sphx_glr_backref_{{fullname}}:

.. minigallery:: {{fullname}}
   :add-heading:
{% endif %}
