# API reference

```{eval-rst}
.. autoclass:: pi5peak.Pi5peak
   :members:

.. autofunction:: pi5peak.tool_spec

.. autofunction:: pi5peak.list_voices

.. autofunction:: pi5peak.find_voice

.. autofunction:: pi5peak.home

.. autodata:: pi5peak.LANGUAGES

.. autoclass:: pi5peak.Voice

.. py:type:: pi5peak.Event

   One event of the daemon, a dict: ``{"type": ..., ...}`` (the types are listed at
   :meth:`Pi5peak.on` and in :doc:`guide/events`). Alias of ``dict[str, Any]``.

.. py:type:: pi5peak.Handler

   A function called with each event of a type (:meth:`Pi5peak.on`); its return value is
   unused. Alias of ``Callable[[Event], Any]``.

.. py:type:: pi5peak.ToolSpec

   A tool as the daemon declares it to the model, a dict: ``{"name", "description",
   "parameters"}``, the parameters a JSON schema of an object (:func:`tool_spec`,
   :meth:`Pi5peak.declare`). Alias of ``dict[str, Any]``.
```
