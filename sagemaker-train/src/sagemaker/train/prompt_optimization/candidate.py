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
"""``PromptOptimizationCandidate``: what a run optimizes (contract).

Built by exactly one of four constructors; each takes only the keys of its kind, so
nothing is inferred from an identifier's shape. :meth:`run_fields` maps the
candidate onto the existing ``RunContext`` target / deploy fields.
"""

from __future__ import absolute_import

import re
from typing import Any, Dict, Optional

from .contract_keys import reject_unknown
from .target_deploy import parse_hub_model_arn
from .telemetry import emit_on_failure
from ._experimental import SINCE as _SINCE, experimental as _experimental

_OWNER = "PromptOptimizationCandidate"

KIND_HUB = "hub"
KIND_PACKAGE = "package"
KIND_BEDROCK = "bedrock"
KIND_ENDPOINT = "endpoint"

_MODEL_PACKAGE_ARN = re.compile(r"^arn:aws[a-z-]*:sagemaker:[^:]+:\d{12}:model-package/.+$")
_ENDPOINT_ARN = re.compile(r"^arn:aws[a-z-]*:sagemaker:[^:]+:\d{12}:endpoint/([^/]+)$")
_ENDPOINT_NAME = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$")
_ROLE_ARN = re.compile(r"^arn:aws[a-z-]*:iam::\d{12}:role/.+$")


def _check_role(role: Optional[str]) -> None:
    if role is not None and not _ROLE_ARN.match(str(role)):
        raise ValueError(
            "[PySDK Error] model_execution_role must be an IAM role ARN; got %r" % (role,)
        )


def _check_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError("[PySDK Error] %s must be a literal bool; got %r" % (name, value))


_PUBLIC_HUB = "SageMakerPublicHub"


def _check_hosting_config_name(value: Optional[str]) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(
            "[PySDK Error] hosting_config_name must be a non-empty string or None; got %r"
            % (value,)
        )


def _check_instance_type(value: Optional[str]) -> None:
    if value is not None and not str(value).startswith("ml."):
        raise ValueError("[PySDK Error] instance_type must be an ml.* type; got %r" % (value,))


@_experimental(since=_SINCE)
class PromptOptimizationCandidate:
    """The model a run optimizes for. Use a ``from_*`` constructor."""

    @emit_on_failure("PromptOptimizationCandidate.__init__", rule="candidate")
    def __init__(self, kind: str, identifier: str, **options: Any):
        if kind not in (KIND_HUB, KIND_PACKAGE, KIND_BEDROCK, KIND_ENDPOINT):
            raise ValueError("[PySDK Error] unknown candidate kind %r" % (kind,))
        self.kind = kind
        self.identifier = identifier
        self.accept_eula: bool = options.pop("accept_eula", False)
        self.instance_type: Optional[str] = options.pop("instance_type", None)
        self.model_execution_role: Optional[str] = options.pop("model_execution_role", None)
        self.hosting_config_name: Optional[str] = options.pop("hosting_config_name", None)
        self.cleanup_after_run: bool = options.pop("cleanup_after_run", True)
        self.inference_component: Optional[str] = options.pop("inference_component", None)
        if options:
            raise ValueError("[PySDK Error] unknown candidate keys: %s" % sorted(options))

    # --- constructors ---------------------------------------------------------- #
    @classmethod
    @emit_on_failure("PromptOptimizationCandidate.from_hub_model", rule="candidate.hub")
    def from_hub_model(
        cls,
        hub_model_arn: str,
        accept_eula: bool = False,
        instance_type: Optional[str] = None,
        model_execution_role: Optional[str] = None,
        cleanup_after_run: bool = True,
        hosting_config_name: Optional[str] = None,
        **unknown: Any,
    ) -> "PromptOptimizationCandidate":
        """A JumpStart hub model; the run deploys ``po-<run id>`` as its endpoint.

        ``hosting_config_name`` picks one of the model's named JumpStart hosting
        (inference) configs, which sets the serving container image and environment.
        None (default) uses the hub's top-ranked config. A name the model does not
        have, or an ``instance_type`` the named config does not support, is refused
        before anything is created. With no ``instance_type``, the named config's
        default instance type is used.
        """
        reject_unknown(_OWNER + ".from_hub_model", unknown, cls.from_hub_model)
        if not parse_hub_model_arn(hub_model_arn):
            raise ValueError(
                "[PySDK Error] from_hub_model needs a hub-content Model ARN "
                "(arn:aws:sagemaker:<region>:<account>:hub-content/<hub>/Model/<id>/<version>); "
                "bare JumpStart ids are rejected. Got %r" % (hub_model_arn,)
            )
        _check_bool("accept_eula", accept_eula)
        _check_bool("cleanup_after_run", cleanup_after_run)
        _check_instance_type(instance_type)
        _check_hosting_config_name(hosting_config_name)
        if hosting_config_name is not None:
            hosting_config_name = hosting_config_name.strip()
            if parse_hub_model_arn(hub_model_arn)[0] != _PUBLIC_HUB:
                raise ValueError(
                    "[PySDK Error] hosting_config_name is only supported for models in the "
                    "%s hub (its hosting configs are read from the public JumpStart specs); "
                    "got hub %r" % (_PUBLIC_HUB, parse_hub_model_arn(hub_model_arn)[0])
                )
        _check_role(model_execution_role)
        return cls(
            KIND_HUB,
            hub_model_arn,
            accept_eula=accept_eula,
            instance_type=instance_type,
            model_execution_role=model_execution_role,
            cleanup_after_run=cleanup_after_run,
            hosting_config_name=hosting_config_name,
        )

    @classmethod
    @emit_on_failure(
        "PromptOptimizationCandidate.from_model_package", rule="candidate.model_package"
    )
    def from_model_package(
        cls,
        model_package_arn: str,
        instance_type: Optional[str] = None,
        model_execution_role: Optional[str] = None,
        cleanup_after_run: bool = True,
        **unknown: Any,
    ) -> "PromptOptimizationCandidate":
        """A fine-tuned model package.

        The run deploys ``po-<run id>`` with ONE inference component, and APO's ``modelId`` is the
        component ARN (not live-tested).
        """
        reject_unknown(_OWNER + ".from_model_package", unknown, cls.from_model_package)
        if not _MODEL_PACKAGE_ARN.match(str(model_package_arn or "")):
            raise ValueError(
                "[PySDK Error] from_model_package needs a model package ARN "
                "(arn:aws:sagemaker:<region>:<account>:model-package/...); got %r"
                % (model_package_arn,)
            )
        _check_bool("cleanup_after_run", cleanup_after_run)
        _check_instance_type(instance_type)
        _check_role(model_execution_role)
        return cls(
            KIND_PACKAGE,
            model_package_arn,
            instance_type=instance_type,
            model_execution_role=model_execution_role,
            cleanup_after_run=cleanup_after_run,
        )

    @classmethod
    @emit_on_failure("PromptOptimizationCandidate.from_bedrock_model", rule="candidate.bedrock")
    def from_bedrock_model(cls, model_id: str, **unknown: Any) -> "PromptOptimizationCandidate":
        """A Bedrock model id, inference profile id or ARN; nothing is deployed."""
        reject_unknown(_OWNER + ".from_bedrock_model", unknown, cls.from_bedrock_model)
        text = str(model_id or "").strip()
        if not text or not isinstance(model_id, str):
            raise ValueError("[PySDK Error] from_bedrock_model needs a model id; got %r" % model_id)
        if text.startswith("arn:") and ":bedrock:" not in text:
            raise ValueError(
                "[PySDK Error] from_bedrock_model takes a Bedrock model id or ARN; got %r. "
                "Use from_hub_model, from_model_package or from_endpoint for SageMaker." % text
            )
        return cls(KIND_BEDROCK, text)

    @classmethod
    @emit_on_failure("PromptOptimizationCandidate.from_endpoint", rule="candidate.endpoint")
    def from_endpoint(
        cls, endpoint: Any, inference_component: Optional[str] = None, **unknown: Any
    ) -> "PromptOptimizationCandidate":
        """An endpoint already serving (name, ARN or ``Endpoint``); never deleted."""
        reject_unknown(_OWNER + ".from_endpoint", unknown, cls.from_endpoint)
        name = getattr(endpoint, "endpoint_name", None) or str(endpoint or "").strip()
        arn = _ENDPOINT_ARN.match(name)
        if arn:
            name = arn.group(1)
        if not _ENDPOINT_NAME.match(name):
            raise ValueError(
                "[PySDK Error] from_endpoint needs an endpoint name or ARN; got %r" % (endpoint,)
            )
        if inference_component is not None and not str(inference_component).strip():
            raise ValueError("[PySDK Error] inference_component must not be empty")
        return cls(KIND_ENDPOINT, name, inference_component=inference_component)

    # --- mapping ---------------------------------------------------------------- #
    @property
    def endpoint_name(self) -> Optional[str]:
        """The endpoint name when the candidate is an endpoint, else None."""
        return self.identifier if self.kind == KIND_ENDPOINT else None

    def run_fields(self, role: Optional[str] = None) -> Dict[str, Any]:
        """The ``RunContext`` target fields for this candidate.

        ``role`` is ``PromptOptimizer.role``: the default ``model_execution_role``.
        """
        if self.kind == KIND_PACKAGE:
            # Deployed as po-<run id> with one inference component (not live-tested).
            return {
                "model": self.identifier,
                "endpoint_name": None,
                "inference_component": None,
                "deploy_instance_type": self.instance_type,
                "deploy_role": self.model_execution_role or role,
            }
        if self.kind == KIND_HUB:
            return {
                "model": self.identifier,
                "endpoint_name": None,
                "inference_component": None,
                "deploy_accept_eula": self.accept_eula,
                "deploy_instance_type": self.instance_type,
                "deploy_config_name": self.hosting_config_name,
                "deploy_role": self.model_execution_role or role,
            }
        if self.kind == KIND_ENDPOINT:
            return {
                "model": self.identifier,
                "endpoint_name": self.identifier,
                "inference_component": self.inference_component,
            }
        return {"model": self.identifier, "endpoint_name": None, "inference_component": None}

    def __repr__(self):
        """A short description with the candidate kind and identifier."""
        return "PromptOptimizationCandidate(kind=%s, identifier=%r)" % (self.kind, self.identifier)
