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
"""Tests for the experimental API marker (``sagemaker.core.experimental``)."""

from __future__ import absolute_import

import contextlib
import inspect
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest
from pydantic import BaseModel

import sagemaker.core
from sagemaker.core.experimental import (
    POLICY_URL,
    ExperimentalInfo,
    SageMakerExperimentalWarning,
    experimental,
    experimental_parameter,
    is_experimental,
    list_experimental,
)

SINCE = "3.28.0"


@experimental(since=SINCE)
class Widget:
    """Build a widget.

    Longer description of the widget.

    Args:
        size (int): The size.
    """

    def __init__(self, size=1):
        self.size = size


@experimental(since=SINCE, note="The return type will change.")
def compute(x, y=2):
    """Add two numbers."""
    return x + y


class Stable:
    """A stable class with one experimental method and one experimental parameter."""

    def __init__(self):
        self.calls = 0

    @experimental(since=SINCE)
    def preview(self, value):
        """Preview a value.

        Args:
            value: The value.
        """
        self.calls += 1
        return value

    @experimental_parameter("grader", since=SINCE)
    def evaluate(self, dataset, grader=None):
        """Evaluate a dataset.

        Args:
            dataset (str): The dataset.
            grader: Optional grader.
        """
        return dataset, grader


def _messages(log):
    return [str(w.message) for w in log if issubclass(w.category, SageMakerExperimentalWarning)]


@contextlib.contextmanager
def recorded(action="always"):
    """Record ``SageMakerExperimentalWarning`` under the given filter action."""
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter(action, SageMakerExperimentalWarning)
        yield log


class TestWarning:
    def test_is_a_future_warning_and_exported_from_core(self):
        assert issubclass(SageMakerExperimentalWarning, FutureWarning)
        assert sagemaker.core.SageMakerExperimentalWarning is SageMakerExperimentalWarning

    def test_class_instantiation_warns_with_message_and_caller_location(self):
        with recorded() as log:
            widget = Widget(size=3)

        assert widget.size == 3
        assert len(log) == 1
        warning = log[0]
        assert warning.category is SageMakerExperimentalWarning
        assert Path(warning.filename).name == Path(__file__).name
        message = str(warning.message)
        assert message.startswith(f"Widget is experimental (added in {SINCE})")
        assert "without a deprecation cycle" in message
        assert 'warnings.simplefilter("ignore", SageMakerExperimentalWarning)' in message
        assert POLICY_URL in message

    def test_message_is_constant_per_api(self):
        # Users who choose the "once" filter rely on the text not varying with arguments.
        with recorded() as log:
            Widget(size=1)
            Widget(size=2)

        assert len(_messages(log)) == 2
        assert len(set(_messages(log))) == 1

    def test_function_call_warns_and_passes_through(self):
        with pytest.warns(SageMakerExperimentalWarning, match="compute is experimental") as log:
            assert compute(1, y=5) == 6
        assert "The return type will change." in str(log[0].message)

    def test_method_warns_and_binds_self(self):
        stable = Stable()
        with pytest.warns(SageMakerExperimentalWarning, match="Stable.preview is experimental"):
            assert stable.preview("v") == "v"
        assert stable.calls == 1

    def test_subclass_of_experimental_class_warns(self):
        class Gadget(Widget):
            def __init__(self):
                super().__init__(size=9)

        with pytest.warns(SageMakerExperimentalWarning, match="Widget is experimental"):
            assert Gadget().size == 9

    def test_user_filters_win_over_the_default(self):
        with recorded("ignore") as log:
            Widget()
        assert _messages(log) == []

        with warnings.catch_warnings():
            warnings.simplefilter("error", SageMakerExperimentalWarning)
            with pytest.raises(SageMakerExperimentalWarning):
                Widget()

    def test_default_warns_on_every_use_in_a_fresh_interpreter(self):
        # pytest's own warning capture restores the filter list around each test, so the
        # SDK default is checked in a fresh interpreter: every use warns, and a user
        # filter set afterwards ("once" here) takes precedence over it.
        script = textwrap.dedent(
            """
            import warnings
            from sagemaker.core.experimental import SageMakerExperimentalWarning, experimental

            assert ("always", None, SageMakerExperimentalWarning, None, 0) in warnings.filters
            print("FILTER_INSTALLED")

            @experimental(since="3.28.0")
            def f():
                return 1

            @experimental(since="3.28.0")
            def g():
                return 2

            for _ in range(3):
                f()
                g()

            warnings.simplefilter("once", SageMakerExperimentalWarning)
            for _ in range(3):
                f()
            """
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env
        )
        assert "FILTER_INSTALLED" in result.stdout
        emitted = [line for line in result.stderr.splitlines() if "is experimental" in line]
        assert len([line for line in emitted if "f is experimental" in line]) == 4, result.stderr
        assert len([line for line in emitted if "g is experimental" in line]) == 3, result.stderr


class TestDocstrings:
    def test_class_banner_follows_the_summary(self):
        doc = Widget.__doc__
        lines = doc.split("\n")
        assert lines[0] == "Build a widget."
        assert lines[1] == ""
        assert lines[2] == ".. warning::"
        assert lines[3].startswith(f"   **Experimental** (added in {SINCE}). This API may change")
        assert POLICY_URL in lines[3]
        assert "Longer description of the widget." in doc
        assert "Args:" in doc and "size (int): The size." in doc
        assert doc.index("Longer description") > doc.index(".. warning::")

    def test_function_banner_includes_note(self):
        doc = compute.__doc__
        assert doc.startswith("Add two numbers.\n\n.. warning::\n")
        assert "The return type will change." in doc

    def test_missing_docstring_gets_only_the_banner(self):
        @experimental(since=SINCE)
        def undocumented():
            pass

        assert undocumented.__doc__.startswith(".. warning::")

    def test_parameter_banner_is_appended(self):
        doc = Stable.evaluate.__doc__
        assert doc.startswith("Evaluate a dataset.")
        assert doc.rstrip().endswith(POLICY_URL)
        assert "**Experimental parameter** ``grader``" in doc
        assert doc.index("grader: Optional grader.") < doc.index(".. warning::")


class TestMetadata:
    def test_function_wrapper_preserves_identity_and_signature(self):
        assert compute.__name__ == "compute"
        assert compute.__qualname__ == "compute"
        assert compute.__module__ == __name__
        assert str(inspect.signature(compute)) == "(x, y=2)"
        assert inspect.unwrap(compute).__name__ == "compute"

    def test_class_keeps_identity_and_signature(self):
        assert Widget.__name__ == "Widget"
        assert str(inspect.signature(Widget)) == "(size=1)"
        assert Widget.__init__.__qualname__ == "Widget.__init__"

    def test_is_experimental(self):
        assert is_experimental(Widget)
        with recorded():
            assert is_experimental(Widget(size=1))
        assert is_experimental(compute)
        assert is_experimental(Stable.preview)
        assert is_experimental(Stable().preview)
        assert not is_experimental(Stable)
        assert not is_experimental(Stable.evaluate)

    def test_registry_lists_classes_functions_and_parameters(self):
        registry = list_experimental()
        assert registry[f"{__name__}.Widget"] == ExperimentalInfo(
            name=f"{__name__}.Widget", kind="class", since=SINCE
        )
        assert registry[f"{__name__}.compute"] == ExperimentalInfo(
            name=f"{__name__}.compute",
            kind="function",
            since=SINCE,
            note="The return type will change.",
        )
        assert registry[f"{__name__}.Stable.evaluate(grader)"].kind == "parameter"
        assert list(registry) == sorted(registry)


class TestExperimentalParameter:
    def test_warns_only_when_the_parameter_is_passed(self):
        stable = Stable()
        with warnings.catch_warnings():
            warnings.simplefilter("error", SageMakerExperimentalWarning)
            assert stable.evaluate("ds") == ("ds", None)
            assert stable.evaluate(dataset="ds") == ("ds", None)

        with pytest.warns(
            SageMakerExperimentalWarning, match="'grader' parameter of Stable.evaluate"
        ):
            assert stable.evaluate("ds", grader="g") == ("ds", "g")

    def test_positional_use_also_warns(self):
        with pytest.warns(SageMakerExperimentalWarning, match="'grader' parameter"):
            assert Stable().evaluate("ds", "g") == ("ds", "g")

    def test_bad_call_raises_the_normal_type_error(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", SageMakerExperimentalWarning)
            with pytest.raises(TypeError):
                Stable().evaluate("ds", "g", "extra")

    def test_unknown_parameter_is_rejected_at_decoration_time(self):
        with pytest.raises(ValueError, match="has no parameter named 'nope'"):

            @experimental_parameter("nope", since=SINCE)
            def f(a):
                return a


class TestEdgeCases:
    def test_class_without_init_still_rejects_arguments(self):
        @experimental(since=SINCE)
        class Bare:
            """Bare."""

        with pytest.warns(SageMakerExperimentalWarning):
            Bare()
        with (
            pytest.raises(TypeError, match=r"Bare\(\) takes no arguments"),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore", SageMakerExperimentalWarning)
            Bare(1)

    def test_class_with_new_but_no_init_keeps_accepting_arguments(self):
        @experimental(since=SINCE)
        class Factory:
            """Factory."""

            def __new__(cls, *args, **kwargs):
                instance = super().__new__(cls)
                instance.args = args
                return instance

        with pytest.warns(SageMakerExperimentalWarning):
            assert Factory(1, 2).args == (1, 2)

    def test_inherited_init_keeps_the_reported_signature(self):
        class Base:
            def __init__(self, size=1):
                self.size = size

        class Creator:
            def __new__(cls, name):
                return super().__new__(cls)

        class Plain:
            """No __init__ or __new__ anywhere."""

        class Sized(Base):
            """Inherits a Python __init__."""

        class Created(Creator):
            """Inherits a Python __new__."""

        class Mixed(Creator, Base):
            """Gets __new__ and __init__ from different bases."""

        class Factory:
            """Own __new__, no __init__."""

            def __new__(cls, *args, **kwargs):
                return super().__new__(cls)

        class Model(BaseModel):
            """A pydantic model, which inherits BaseModel.__init__."""

            size: int = 1

        for cls in (Plain, Sized, Created, Mixed, Factory, Model):
            before = inspect.signature(cls)
            experimental(since=SINCE)(cls)
            assert inspect.signature(cls) == before, cls.__name__

    def test_subclass_adding_new_to_a_class_without_init_accepts_arguments(self):
        @experimental(since=SINCE)
        class Bare:
            """Bare."""

        class Child(Bare):
            def __new__(cls, *args, **kwargs):
                instance = super().__new__(cls)
                instance.args = args
                return instance

        with pytest.warns(SageMakerExperimentalWarning):
            assert Child(1, 2).args == (1, 2)

    def test_init_of_a_later_class_in_the_mro_still_runs(self):
        class Base:
            def __init__(self, size):
                self.size = size

        class Mixin(Base):
            def __init__(self, *args, **kwargs):
                self.mixed = True
                super().__init__(*args, **kwargs)

        @experimental(since=SINCE)
        class Bare:
            """Defines no __init__."""

        @experimental(since=SINCE)
        class Sized(Base):
            """Inherits Base.__init__."""

        class Combined(Bare, Base):
            pass

        class Cooperative(Sized, Mixin):
            pass

        with recorded():
            assert Combined(3).size == 3
            cooperative = Cooperative(4)
        assert (cooperative.size, cooperative.mixed) == (4, True)

    def test_pydantic_model(self):
        @experimental(since=SINCE)
        class Config(BaseModel):
            """Config."""

            size: int = 1

        with pytest.warns(SageMakerExperimentalWarning, match="Config is experimental"):
            assert Config(size=4).size == 4
        assert Config.__doc__.startswith("Config.\n\n.. warning::")

    def test_dataclass_order(self):
        from dataclasses import dataclass

        @experimental(since=SINCE)
        @dataclass
        class Point:
            """Point."""

            x: int = 0

        with pytest.warns(SageMakerExperimentalWarning):
            assert Point(x=2).x == 2
        assert str(inspect.signature(Point)) == "(x: int = 0) -> None"

    def test_static_and_class_methods(self):
        class Holder:
            @staticmethod
            @experimental(since=SINCE)
            def build(value):
                return value

            @classmethod
            @experimental(since=SINCE)
            def make(cls, value):
                return cls, value

        with pytest.warns(SageMakerExperimentalWarning, match="Holder.build is experimental"):
            assert Holder.build(1) == 1
        with pytest.warns(SageMakerExperimentalWarning, match="Holder.make is experimental"):
            assert Holder.make(2) == (Holder, 2)

    @pytest.mark.parametrize("wrong", [staticmethod(lambda: None), classmethod(lambda cls: None)])
    def test_rejects_decorator_above_staticmethod_or_classmethod(self, wrong):
        with pytest.raises(TypeError, match="below @staticmethod"):
            experimental(since=SINCE)(wrong)

    def test_rejects_non_callables_and_bad_since(self):
        with pytest.raises(TypeError, match="supports classes and functions"):
            experimental(since=SINCE)(42)
        with pytest.raises(ValueError, match="since"):
            experimental(since="")
        with pytest.raises(ValueError, match="since"):
            experimental_parameter("x", since=None)
