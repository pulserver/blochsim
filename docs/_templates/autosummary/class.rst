{{ name | escape | underline}}

.. currentmodule:: {{ module }}

{% set own = methods | reject("in", inherited_from_torch) | reject("in", ["__init__", "forward", "A"]) | list -%}
.. autoclass:: {{ objname }}
{%- if fullname.startswith("blochsim.models.") %}
{%- if "layout" in methods %}
   :members: layout
{%- elif "evaluate" in methods %}
   :members: evaluate
{%- endif %}
{%- else %}
   :members: {{ own | join(", ") }}
   :special-members: __call__, __matmul__
{%- endif %}

{% if fullname not in ("blochsim.SignalModel", "blochsim.EPGModel", "blochsim.ClosedFormModel", "blochsim.estimators.Estimator") %}
.. _sphx_glr_backref_{{fullname}}:

.. minigallery:: {{fullname}}
   :add-heading:
{% endif %}
