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
"""The properties definitions for workflow."""

from __future__ import absolute_import

from abc import ABCMeta
from typing import Dict, Union, List, TYPE_CHECKING

import attr

import botocore.exceptions
import botocore.loaders

from sagemaker.core.helper.pipeline_variable import PipelineVariable
from sagemaker.core.workflow.step_outputs import StepOutput

if TYPE_CHECKING:
    from sagemaker.mlops.workflow.steps import Step


class PropertiesMeta(ABCMeta):
    """Load an internal shapes attribute from the botocore service model

    for sagemaker, emr, athena, and bedrock services.
    """

    _shapes_map = dict()
    _primitive_types = {"string", "boolean", "integer", "float"}

    def __new__(mcs, *args, **kwargs):
        """Loads up the shapes from the botocore service model."""
        if len(mcs._shapes_map.keys()) == 0:
            loader = botocore.loaders.Loader()

            sagemaker_model = loader.load_service_model("sagemaker", "service-2")
            emr_model = loader.load_service_model("emr", "service-2")
            athena_model = loader.load_service_model("athena", "service-2")
            mcs._shapes_map["sagemaker"] = sagemaker_model["shapes"]
            mcs._shapes_map["emr"] = emr_model["shapes"]
            mcs._shapes_map["athena"] = athena_model["shapes"]

        return super().__new__(mcs, *args, **kwargs)

    @classmethod
    def _load_bedrock_shapes(mcs) -> Dict:
        """Load the bedrock shapes on first use and cache them.

        Loaded lazily so that users who never build a bedrock ``Properties`` do not
        pay for parsing the service model. Older botocore builds may not ship the
        bedrock model; the map is then empty.
        """
        if "bedrock" not in mcs._shapes_map:
            try:
                model = botocore.loaders.Loader().load_service_model("bedrock", "service-2")
                mcs._shapes_map["bedrock"] = model["shapes"]
            except botocore.exceptions.UnknownServiceError:
                mcs._shapes_map["bedrock"] = {}
        return mcs._shapes_map["bedrock"]


class Properties(StepOutput, metaclass=PropertiesMeta):
    """Properties for use in workflow expressions."""

    def __init__(
        self,
        step_name: str,
        path: str = None,
        shape_name: str = None,
        shape_names: List[str] = None,
        service_name: str = "sagemaker",
        step: "Step" = None,
    ):
        """Create a Properties instance representing the given shape.

        Args:
            step_name (str): The name of the Step this Property belongs to.
            path (str): The relative path of this Property value.
            shape_name (str): The botocore service model shape name.
            shape_names (str): A List of the botocore service model shape name.
            step (Step): The Step object this Property belongs to.
        """
        super().__init__(step)
        self.step_name = step_name
        self.path = path

        shape_names = [] if shape_names is None else shape_names
        self._shape_names = shape_names if shape_name is None else [shape_name] + shape_names

        if service_name == "bedrock":
            PropertiesMeta._load_bedrock_shapes()
        shapes = Properties._shapes_map.get(service_name, {})

        for name in self._shape_names:
            shape = shapes.get(name, {})
            shape_type = shape.get("type")
            if shape_type in Properties._primitive_types:
                self.__str__ = name
            elif shape_type == "structure":
                members = shape["members"]
                for key, info in members.items():
                    if shapes.get(info["shape"], {}).get("type") == "list":
                        self.__dict__[key] = PropertiesList(
                            step_name=step_name,
                            path=".".join(filter(None, (path, key))),
                            shape_name=info["shape"],
                            service_name=service_name,
                            step=self._step,
                        )
                    elif shapes.get(info["shape"], {}).get("type") == "map":
                        self.__dict__[key] = PropertiesMap(
                            step_name=step_name,
                            path=".".join(filter(None, (path, key))),
                            shape_name=info["shape"],
                            service_name=service_name,
                            step=self._step,
                        )
                    else:
                        self.__dict__[key] = Properties(
                            step_name=step_name,
                            path=".".join(filter(None, (path, key))),
                            shape_name=info["shape"],
                            service_name=service_name,
                            step=self._step,
                        )

    @property
    def expr(self):
        """The 'Get' expression dict for a `Properties`."""
        prefix = f"Steps.{self.step_name}"
        full_path = prefix if self.path is None else f"{prefix}.{self.path}"
        return {"Get": full_path}

    @property
    def _referenced_steps(self) -> List[Union[str, "Step"]]:
        """List of step names that this function depends on."""
        if self._step:
            return [self._step]
        return [self.step_name]

    def __reduce__(self):
        """Reduce the Properties object to a tuple of args for pickling.

        self._step is not picklable, so we need to remove it from the object.
        """
        return Properties, (self.step_name, self.path, None, self._shape_names)

    @property
    def _pickleable(self):
        """The pickleable object that can be passed to a remote function invocation."""

        from sagemaker.core.remote_function.core.pipeline_variables import _Properties

        prefix = f"Steps.{self.step_name}"
        full_path = prefix if self.path is None else f"{prefix}.{self.path}"
        return _Properties(path=full_path)


class PropertiesList(Properties):
    """PropertiesList for use in workflow expressions."""

    def __init__(
        self,
        step_name: str,
        path: str,
        shape_name: str = None,
        service_name: str = "sagemaker",
        step: "Step" = None,
    ):
        """Create a PropertiesList instance representing the given shape.

        Args:
            step_name (str): The name of the Step this Property belongs to.
            path (str): The relative path of this Property value.
            shape_name (str): The botocore service model shape name.
            service_name (str): The botocore service name.
        """
        super(PropertiesList, self).__init__(step_name, path, shape_name, step=step)
        self.shape_name = shape_name
        self.service_name = service_name
        self._items: Dict[Union[int, str], Properties] = dict()

    def __getitem__(self, item: Union[int, str]):
        """Populate the indexing item with a Property, for both lists and dictionaries.

        Args:
            item (Union[int, str]): The index of the item in sequence.
        """
        if item not in self._items.keys():
            shape = Properties._shapes_map.get(self.service_name, {}).get(self.shape_name)
            member = shape["member"]["shape"]
            if isinstance(item, str):
                property_item = Properties(
                    self.step_name,
                    f"{self.path}['{item}']",
                    member,
                    step=self._step,
                )
            else:
                property_item = Properties(
                    self.step_name,
                    f"{self.path}[{item}]",
                    member,
                    step=self._step,
                )
            self._items[item] = property_item

        return self._items.get(item)

    def __reduce__(self):
        """Reduce the Properties object to a tuple of args for pickling.

        self._step is not pickleable, so we need to remove it from the object.
        """
        return Properties, (self.step_name, self.path, self.shape_name)


class PropertiesMap(Properties):
    """PropertiesMap for use in workflow expressions."""

    def __init__(
        self,
        step_name: str,
        path: str,
        shape_name: str = None,
        service_name: str = "sagemaker",
        step: "Step" = None,
    ):
        """Create a PropertiesMap instance representing the given shape.

        Args:
            step_name (str): The name of the Step this Property belongs to.
            path (str): The relative path of this Property value.
            shape_name (str): The botocore service model shape name.
            service_name (str): The botocore service name.
        """
        super(PropertiesMap, self).__init__(step_name, path, shape_name, step=step)
        self.shape_name = shape_name
        self.service_name = service_name
        self._items: Dict[Union[int, str], Properties] = dict()

    def __getitem__(self, item: Union[int, str]):
        """Populate the indexing item with a Property, for both lists and dictionaries.

        Args:
            item (Union[int, str]): The index of the item in sequence.
        """
        if item not in self._items.keys():
            shape = Properties._shapes_map.get(self.service_name, {}).get(self.shape_name)
            member = shape["value"]["shape"]
            if isinstance(item, str):
                property_item = Properties(
                    self.step_name, f"{self.path}['{item}']", member, step=self._step
                )
            else:
                property_item = Properties(
                    self.step_name, f"{self.path}[{item}]", member, step=self._step
                )
            self._items[item] = property_item

        return self._items.get(item)

    def __reduce__(self):
        """Reduce the Properties object to a tuple of args for pickling.

        self._step is not pickleable, so we need to remove it from the object.
        """
        return Properties, (self.step_name, self.path, self.shape_name)


class _PropertiesJsonDocument(Properties):
    """A string property whose value is a JSON document a reference may descend into.

    The service model types the member as a plain string, so no members below it are
    modeled. Accessing a PascalCase attribute, or indexing, returns a reference one
    level deeper (``Steps.<name>.JobConfigDocument.DatasetArn``,
    ``...OutputDatasetArns[0]``). Nothing is checked here: the pipeline service parses
    the JSON when it resolves the reference at execution time.

    Only names starting with an upper-case letter are treated as JSON keys, so other
    attribute probes (``hasattr(value, "arn")``, copy and pickle hooks) still raise
    ``AttributeError``.
    """

    def __getattr__(self, name: str):
        """Return a reference to the JSON key ``name`` inside this document."""
        if not name[:1].isupper():
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return _PropertiesJsonDocument(self.step_name, f"{self.path}.{name}", step=self._step)

    def __getitem__(self, item: Union[int, str]):
        """Return a reference to the list index or JSON key ``item`` inside this document."""
        suffix = f"['{item}']" if isinstance(item, str) else f"[{item}]"
        return _PropertiesJsonDocument(self.step_name, f"{self.path}{suffix}", step=self._step)


@attr.s
class PropertyFile(PipelineVariable):
    """Provides a property file struct.

    Attributes:
        name (str): The name of the property file for reference with `JsonGet` functions.
        output_name (str): The name of the processing job output channel.
        path (str): The path to the file at the output channel location.
    """

    name: str = attr.ib()
    output_name: str = attr.ib()
    path: str = attr.ib()

    @property
    def expr(self) -> Dict[str, str]:
        """The expression dict for a `PropertyFile`."""
        return {
            "PropertyFileName": self.name,
            "OutputName": self.output_name,
            "FilePath": self.path,
        }

    @property
    def _referenced_steps(self) -> List[Union[str, "Step"]]:
        """List of steps that this property file depends on."""
        return []
