# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""Mark SDK interfaces as experimental.

An experimental interface ships in a regular release so users can try it and give
feedback, but it is outside the SDK's compatibility promise: it may change or be
removed in a later minor release without a deprecation cycle. Marking an interface
with :func:`experimental` does three things:

1. Adds an "Experimental" warning box to its docstring, so the API reference,
   ``help()`` and notebook help (``?`` / Shift+Tab) show the status.
2. Emits a :class:`SageMakerExperimentalWarning` when the interface is used
   (a class is instantiated or a function is called).
3. Records the interface, so :func:`list_experimental` can report every
   experimental API together with the release it was added in.

How often the warning is shown is decided by the standard :mod:`warnings` filters,
not by this module. The SDK's default shows it on every use; any filter set by the
user or on the command line takes precedence::

    import warnings
    from sagemaker.core import SageMakerExperimentalWarning

    warnings.simplefilter("ignore", SageMakerExperimentalWarning)  # silence
    warnings.simplefilter("once", SageMakerExperimentalWarning)  # once per process per API
    warnings.simplefilter("error", SageMakerExperimentalWarning)  # fail fast, e.g. in CI

The same works from the command line or ``PYTHONWARNINGS``, for example
``python -W ignore::sagemaker.core.experimental.SageMakerExperimentalWarning``.

When an interface becomes stable, delete the decorator. Its name and import path do
not change, so no user code changes.
"""

from __future__ import annotations

import functools
import inspect
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, TypeVar

__all__ = [
    "SageMakerExperimentalWarning",
    "ExperimentalInfo",
    "experimental",
    "experimental_parameter",
    "is_experimental",
    "list_experimental",
]

POLICY_URL = "https://sagemaker.readthedocs.io/en/stable/lifecycle.html#experimental-apis"

_T = TypeVar("_T")

# Marks the ``__init__`` added to a class that defines none of its own.
_INHERITED_INIT = "__sagemaker_experimental_inherited_init__"
_SELF = inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)


class SageMakerExperimentalWarning(FutureWarning):
    """Warns that an experimental SDK interface is in use.

    Subclasses ``FutureWarning`` so end users see it by default; Python hides
    ``DeprecationWarning`` outside ``__main__``.
    """


# Default visibility: on every use. Without a filter Python would apply its "default"
# action and show the warning once per calling line, so a notebook would see it once
# per cell. ``append=True`` places this filter behind every filter already set by the
# user or the interpreter (``-W``, ``PYTHONWARNINGS``), and a filter added later goes
# in front of it, so a user's choice (ignore, once, error) always wins.
warnings.simplefilter("always", SageMakerExperimentalWarning, append=True)


@dataclass(frozen=True)
class ExperimentalInfo:
    """Describes one experimental interface.

    Attributes:
        name (str): Fully qualified name, e.g. ``sagemaker.train.foo.Bar``. For a
            parameter: ``sagemaker.train.foo.bar(param)``.
        kind (str): ``"class"``, ``"function"`` or ``"parameter"``.
        since (str): SDK version the interface was added in, e.g. ``"3.28.0"``.
        note (Optional[str]): Extra text shown to users, e.g. what is expected to change.
    """

    name: str
    kind: str
    since: str
    note: Optional[str] = None


_REGISTRY: Dict[str, ExperimentalInfo] = {}


def experimental(*, since: str, note: Optional[str] = None) -> Callable[[_T], _T]:
    """Mark a class or function as experimental.

    The decorated interface gets an "Experimental" warning box in its docstring and
    emits a :class:`SageMakerExperimentalWarning` when it is used: on instantiation
    for a class (subclasses included), on each call for a function or method. How
    often the warning is shown is left to the :mod:`warnings` filters; the SDK
    default shows it on every use.

    Apply it as the outermost decorator, so the warning points at the caller's line
    and nothing above it (such as ``@dataclass``) replaces the wrapped ``__init__``.
    The exceptions are ``@staticmethod``, ``@classmethod`` and ``@property``, which
    go above it. A class that defines no ``__init__`` of its own gets one that warns
    and then continues with ``super().__init__()``, so construction follows the MRO
    as before, mixins included.

    Usage::

        @experimental(since="3.28.0")
        class PromptOptimizer:
            ...

        @experimental(since="3.28.0", note="The return type will become a dataclass.")
        def quick_eval(endpoint_name: str) -> dict:
            ...

    Args:
        since (str): SDK version the interface was added in, e.g. ``"3.28.0"``. Lets
            release tooling report how long an API has stayed experimental.
        note (Optional[str]): Extra text for the docstring and the warning, e.g. what
            is expected to change.

    Returns:
        The decorator. It returns the class itself, or a wrapper that preserves the
        function's signature and metadata.

    Raises:
        TypeError: If applied to anything other than a class or a plain function, for
            example above ``@staticmethod``, ``@classmethod`` or ``@property``.
        ValueError: If ``since`` is empty.
    """
    _validate_since(since)

    def decorate(obj: _T) -> _T:
        if isinstance(obj, (staticmethod, classmethod, property)):
            raise TypeError(
                "@experimental must be applied below @staticmethod, @classmethod or "
                "@property, directly on the function"
            )
        if inspect.isclass(obj):
            kind = "class"
        elif inspect.isfunction(obj):
            kind = "function"
        else:
            raise TypeError(
                f"@experimental supports classes and functions, got {type(obj).__name__}"
            )

        info = ExperimentalInfo(name=_qualname(obj), kind=kind, since=since, note=note)
        _REGISTRY[info.name] = info
        message = _message(f"{obj.__qualname__} is experimental", since, note)
        banner = _banner(f"**Experimental** (added in {since}). This API", note)

        if kind == "class":
            return _decorate_class(obj, info, message, banner)
        return _decorate_function(obj, info, message, banner)

    return decorate


def experimental_parameter(
    name: str, *, since: str, note: Optional[str] = None
) -> Callable[[_T], _T]:
    """Mark one parameter of an otherwise stable function or method as experimental.

    The warning is emitted only when a caller passes the parameter, by keyword or by
    position. The docstring gets a warning box naming the parameter. Apply it as the
    outermost decorator, like :func:`experimental`.

    Usage::

        class Evaluator:
            @experimental_parameter("grader", since="3.28.0")
            def evaluate(self, dataset: str, grader: Optional[Grader] = None):
                ...

    Args:
        name (str): The parameter name as it appears in the signature.
        since (str): SDK version the parameter was added in, e.g. ``"3.28.0"``.
        note (Optional[str]): Extra text for the docstring and the warning.

    Returns:
        The decorator. It returns a wrapper that preserves the function's signature
        and metadata.

    Raises:
        TypeError: If applied to anything other than a plain function.
        ValueError: If ``since`` is empty or the function has no parameter ``name``.
    """
    _validate_since(since)

    def decorate(func: _T) -> _T:
        if not inspect.isfunction(func):
            raise TypeError(
                "@experimental_parameter must be applied directly on a function, got "
                f"{type(func).__name__}"
            )
        signature = inspect.signature(func)
        if name not in signature.parameters:
            raise ValueError(f"{func.__qualname__}() has no parameter named {name!r}")

        info = ExperimentalInfo(
            name=f"{_qualname(func)}({name})", kind="parameter", since=since, note=note
        )
        _REGISTRY[info.name] = info
        message = _message(
            f"The {name!r} parameter of {func.__qualname__} is experimental", since, note
        )
        banner = _banner(
            f"**Experimental parameter** ``{name}`` (added in {since}). This parameter", note
        )

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if _is_passed(signature, name, args, kwargs):
                warnings.warn(message, SageMakerExperimentalWarning, stacklevel=2)
            return func(*args, **kwargs)

        wrapper.__doc__ = _append_paragraph(func.__doc__, banner)
        return wrapper

    return decorate


def is_experimental(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is marked experimental.

    ``obj`` can be a decorated class, one of its subclasses or instances, or a
    decorated function or method. Parameters marked with
    :func:`experimental_parameter` are not reported here; see :func:`list_experimental`.
    """
    return getattr(obj, "__sagemaker_experimental__", None) is not None


def list_experimental() -> Dict[str, ExperimentalInfo]:
    """Return every experimental interface registered so far, keyed by qualified name.

    Only interfaces whose modules have been imported are included. Release tooling can
    use the ``since`` field to find APIs that have stayed experimental for too long.
    """
    return dict(sorted(_REGISTRY.items()))


def _validate_since(since: Any) -> None:
    if not isinstance(since, str) or not since.strip():
        raise ValueError(
            "'since' must be the SDK version the interface was added in, e.g. since='3.28.0'"
        )


def _qualname(obj: Any) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"


def _message(subject: str, since: str, note: Optional[str]) -> str:
    text = (
        f"{subject} (added in {since}): it may change or be removed in a later minor "
        "release without a deprecation cycle."
    )
    if note:
        text += f" {note}"
    return (
        f"{text} Silence this warning with "
        'warnings.simplefilter("ignore", SageMakerExperimentalWarning); '
        f"see {POLICY_URL}"
    )


def _banner(subject: str, note: Optional[str]) -> str:
    """Build the RST warning box inserted into docstrings."""
    text = (
        f"{subject} may change or be removed in a later minor release without a "
        "deprecation cycle."
    )
    if note:
        text += f" {note}"
    return f".. warning::\n   {text} See {POLICY_URL}"


def _insert_after_summary(doc: Optional[str], block: str) -> str:
    """Return ``doc`` with ``block`` inserted as a paragraph after the summary.

    The summary (first paragraph) stays first, so autosummary tables, ``help()`` and
    IDE hovers keep showing it; ``block`` follows as its own paragraph.
    """
    text = inspect.cleandoc(doc) if doc else ""
    if not text:
        return block
    lines = text.split("\n")
    end = next((i for i, line in enumerate(lines) if not line.strip()), len(lines))
    summary, rest = "\n".join(lines[:end]), "\n".join(lines[end:])
    return f"{summary}\n\n{block}\n{rest}" if rest else f"{summary}\n\n{block}"


def _append_paragraph(doc: Optional[str], block: str) -> str:
    text = inspect.cleandoc(doc) if doc else ""
    return f"{text}\n\n{block}" if text else block


def _is_passed(signature: inspect.Signature, name: str, args: tuple, kwargs: dict) -> bool:
    if name in kwargs:
        return True
    try:
        bound = signature.bind_partial(*args, **kwargs)
    except TypeError:
        return False  # the call itself raises the proper error
    return name in bound.arguments


def _decorate_class(cls: type, info: ExperimentalInfo, message: str, banner: str) -> type:
    if "__init__" in vars(cls):
        original_init = cls.__init__

        @functools.wraps(original_init)
        def init(self: Any, *args: Any, **kwargs: Any) -> None:
            warnings.warn(message, SageMakerExperimentalWarning, stacklevel=2)
            original_init(self, *args, **kwargs)

    else:
        init = _inherited_init(cls, message)

    cls.__init__ = init
    cls.__doc__ = _insert_after_summary(cls.__doc__, banner)
    cls.__sagemaker_experimental__ = info
    return cls


def _inherited_init(cls: type, message: str) -> Callable[..., None]:
    """Build the ``__init__`` for a marked class that defines none of its own.

    It warns, then continues with ``super().__init__`` at call time, so construction
    follows the MRO of the instance's type as it did before the class was marked,
    including the ``__init__`` of a mixin that a subclass places after it.
    """

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        warnings.warn(message, SageMakerExperimentalWarning, stacklevel=2)
        if args or kwargs:
            args, kwargs = _object_init_arguments(cls, type(self), args, kwargs)
        super(cls, self).__init__(*args, **kwargs)

    init.__module__ = cls.__module__
    init.__name__ = "__init__"
    init.__qualname__ = f"{cls.__qualname__}.__init__"
    setattr(init, _INHERITED_INIT, True)
    # Report the signature the class had before it was marked. It is computed once, so
    # a subclass that adds a base with its own ``__init__`` after this class reports
    # this class's signature; how such a subclass is constructed is unaffected.
    try:
        signature = inspect.signature(cls)
        init.__signature__ = signature.replace(parameters=[_SELF, *signature.parameters.values()])
    except (TypeError, ValueError):
        pass  # no signature to preserve; keep the generic one
    return init


def _object_init_arguments(cls: type, instance_type: type, args: tuple, kwargs: dict) -> tuple:
    """Apply ``object.__init__``'s extra-argument rules as if ``cls`` had no ``__init__``.

    Python rejects extra arguments with "X() takes no arguments" when no class in the
    MRO defines ``__init__`` or ``__new__``, and ignores them when only ``__new__`` is
    defined. The ``__init__`` added by the marker would turn both cases into an error
    from ``object.__init__``, so apply the rules here when the next ``__init__`` after
    ``cls`` is object's.
    """
    mro = instance_type.__mro__
    if cls not in mro:
        return args, kwargs  # super() raises the proper TypeError
    following = mro[mro.index(cls) + 1 :]
    if next((k for k in following if "__init__" in vars(k)), object) is not object:
        return args, kwargs
    if any(_defines_init(k) for k in mro[:-1]):
        return args, kwargs  # object.__init__ rejects them, as it did before
    if instance_type.__new__ is object.__new__:
        raise TypeError(f"{instance_type.__name__}() takes no arguments")
    return (), {}


def _defines_init(klass: type) -> bool:
    init = vars(klass).get("__init__")
    return init is not None and not getattr(init, _INHERITED_INIT, False)


def _decorate_function(
    func: Callable[..., Any], info: ExperimentalInfo, message: str, banner: str
) -> Callable[..., Any]:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        warnings.warn(message, SageMakerExperimentalWarning, stacklevel=2)
        return func(*args, **kwargs)

    wrapper.__doc__ = _insert_after_summary(func.__doc__, banner)
    wrapper.__sagemaker_experimental__ = info
    return wrapper
