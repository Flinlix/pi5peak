"""Tool specs (name, description, JSON schema of the parameters) from a function's signature."""

from __future__ import annotations

import enum
import inspect
import json
import types
import typing
from collections.abc import Callable
from typing import Any

ToolSpec = dict[str, Any]
"""``{"name", "description", "parameters"}``, as the daemon declares a tool to the model."""


def _enum_type(vals: list[Any], tp: Any) -> str:
    """The JSON type of the values of a Literal or an Enum: all of one type (bool is checked
    before int, which it is a subclass of)."""
    if all(isinstance(v, bool) for v in vals):
        return "boolean"
    if all(isinstance(v, str) for v in vals):
        return "string"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        return "integer"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return "number"
    raise TypeError(f"the values of {tp} must be all str, all bool or all numbers")


def _schema(tp: Any) -> tuple[dict[str, Any], bool]:
    """JSON schema of a parameter annotation, and whether it may be None."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Annotated:
        s, nullable = _schema(args[0])
        for extra in args[1:]:
            if isinstance(extra, str):
                s["description"] = extra
        return s, nullable
    if origin is typing.Union or isinstance(tp, types.UnionType):
        rest = [a for a in args if a is not type(None)]
        if len(rest) != 1:
            raise TypeError(f"a parameter may be one type or that type or None, not {tp}")
        s, _ = _schema(rest[0])
        if len(rest) < len(args):
            s["nullable"] = True
        return s, len(rest) < len(args)
    if origin is typing.Literal:
        vals = list(args)
        return {"type": _enum_type(vals, tp), "enum": vals}, False
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        evals = [m.value for m in tp]
        return {"type": _enum_type(evals, tp), "enum": evals}, False
    if tp is str:
        return {"type": "string"}, False
    if tp is bool:
        return {"type": "boolean"}, False
    if tp is int:
        return {"type": "integer"}, False
    if tp is float:
        return {"type": "number"}, False
    if origin is tuple and args and (len(args) != 2 or args[1] is not Ellipsis):
        raise TypeError(f"a tuple parameter is tuple[X, ...] (one type for every item), not {tp}")
    if origin in (list, tuple) or tp in (list, tuple):
        s = {"type": "array"}
        if args:
            s["items"], _ = _schema(args[0])
        return s, False
    if origin is dict or tp is dict:
        return {"type": "object"}, False
    raise TypeError(f"unsupported parameter type {tp}")


def tool_spec(fn: Callable[..., Any], name: str | None = None, description: str | None = None) -> ToolSpec:
    """The spec of a tool: the function's docstring (or ``description``) and its annotated
    parameters; a parameter without a default is required.

    Parameter types: ``str``, ``int``, ``float``, ``bool``, ``list[...]``, ``tuple[X, ...]``,
    ``dict``, ``Literal[...]`` and an ``Enum`` (values all of one type), ``X | None``, and
    ``Annotated[X, "description"]``.

    Raises:
        TypeError: the function is async, has no description, a parameter is positional-only,
            variadic or unannotated, or its type is not one of the above.
    """
    if inspect.iscoroutinefunction(fn):
        raise TypeError(f"{fn.__name__}: async tools are not supported")
    desc = description or inspect.getdoc(fn)
    if not desc:
        raise TypeError(f"{fn.__name__}: a tool needs a description (a docstring)")
    sig = inspect.signature(fn, eval_str=True)
    props: dict[str, Any] = {}
    required: list[str] = []
    for p in sig.parameters.values():
        if p.kind in (p.POSITIONAL_ONLY, p.VAR_POSITIONAL, p.VAR_KEYWORD):
            raise TypeError(f"{fn.__name__}: parameter {p.name} must be a named parameter")
        if p.annotation is inspect.Parameter.empty:
            raise TypeError(f"{fn.__name__}: parameter {p.name} needs a type annotation")
        s, _ = _schema(p.annotation)
        if p.default is inspect.Parameter.empty:
            required.append(p.name)
        else:
            try:
                # a default JSON cannot write (an object, inf, NaN) is left out of the spec: the
                # daemon's JSON has no Infinity or NaN either
                json.dumps(p.default, allow_nan=False)
                s["default"] = p.default
            except (TypeError, ValueError):
                pass
        props[p.name] = s
    params: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        params["required"] = required
    return {"name": name or fn.__name__, "description": desc, "parameters": params}


def _convert(tp: Any, v: Any) -> Any:
    """A JSON value as a parameter of this annotation takes it: an Enum's member for its value,
    a tuple for a list, also inside lists, tuples and ``X | None``."""
    if v is None:
        return None
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Annotated:
        return _convert(args[0], v)
    if origin is typing.Union or isinstance(tp, types.UnionType):
        rest = [a for a in args if a is not type(None)]
        return _convert(rest[0], v) if len(rest) == 1 else v
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return tp(v)   # ValueError: not one of its values
    if isinstance(v, list) and (origin in (list, tuple) or tp in (list, tuple)):
        items = [_convert(args[0], x) for x in v] if args else v
        return tuple(items) if origin is tuple or tp is tuple else items
    return v


def convert_arguments(sig: inspect.Signature, args: dict[str, Any]) -> dict[str, Any]:
    """The JSON arguments of a call, bound to a tool's signature and converted to what its
    parameters take (:func:`_convert`).

    Raises:
        TypeError: an argument is missing or unknown.
        ValueError: a value is none of an Enum's.
    """
    bound = sig.bind(**args)
    return {k: _convert(sig.parameters[k].annotation, v) for k, v in bound.arguments.items()}
