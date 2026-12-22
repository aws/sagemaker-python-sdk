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
"""Prompt Management seam for PUBLISHING (Decision 8).

Both prompts become Bedrock Prompt Management versions. For a Bedrock target the
variant's ``modelId`` is the Bedrock model; for a SageMaker target it is the
endpoint (or inference-component) ARN, also kept as ``targetArn`` variant metadata.
``boto3`` is imported
lazily in the real store so the module stays import-light / offline.
"""

from __future__ import absolute_import

import abc
import logging
from typing import Any, Dict, List, Optional

_logger = logging.getLogger(__name__)


class PromptStore(abc.ABC):
    """Stores a prompt template and returns its version ARN."""

    @abc.abstractmethod
    def publish(
        self,
        name: str,
        template_text: str,
        variables: List[str],
        model_id: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
        tags: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Create a prompt + version; return the version ARN.

        ``tags`` (``[{Key, Value}]``) go on the prompt and its version.
        """


class StubPromptStore(PromptStore):
    """Offline default: returns a deterministic fake ARN, no AWS."""

    def publish(self, name, template_text, variables, model_id=None, metadata=None, tags=None):
        """Return a stub prompt version ARN for ``name``."""
        return "arn:aws:bedrock:us-west-2:000000000000:prompt/%s:1" % name


class BedrockPromptStore(PromptStore):
    """Real store: bedrock-agent CreatePrompt + CreatePromptVersion."""

    def __init__(self, region: Optional[str] = None):
        self.region = region

    def publish(self, name, template_text, variables, model_id=None, metadata=None, tags=None):
        """Create a prompt and a version in Bedrock Prompt Management and return the version ARN."""
        import boto3

        from .tags import as_map

        client = boto3.client("bedrock-agent", region_name=self.region)
        variant: Dict[str, Any] = {
            "name": "v1",
            "templateType": "TEXT",
            "templateConfiguration": {
                "text": {
                    "text": template_text,
                    "inputVariables": [{"name": v} for v in variables],
                }
            },
        }
        if model_id:
            variant["modelId"] = model_id  # Bedrock model id or SageMaker target ARN
        if metadata:
            variant["metadata"] = [{"key": k, "value": str(v)} for k, v in metadata.items()]
        # The same tags go on the prompt and on its version: under the managed policy
        # both creates require them (and admit no other key), so there is no fallback.
        tag_kwargs = {"tags": as_map(tags)} if tags else {}

        try:
            created = client.create_prompt(
                name=name, defaultVariant="v1", variants=[variant], **tag_kwargs
            )
            pid = created["id"]
            created_arn = created.get("arn")
        except client.exceptions.ConflictException:
            # A retried step: the prompt exists. Reuse a version that already holds
            # this text instead of adding another one (idempotent publish).
            pid, created_arn = self._find_prompt(client, name)
            existing = self._matching_version(client, pid, template_text, model_id)
            if existing:
                _logger.info("PUBLISHING: reusing prompt %s version %s", name, existing)
                return existing
            client.update_prompt(
                promptIdentifier=pid, name=name, defaultVariant="v1", variants=[variant]
            )
        version = client.create_prompt_version(promptIdentifier=pid, **tag_kwargs)
        arn = version.get("arn") or created_arn
        _logger.info("PUBLISHING: stored prompt %s -> %s", name, arn)
        return arn

    @staticmethod
    def _variant_text(prompt: Dict[str, Any]) -> Optional[str]:
        for variant in prompt.get("variants") or []:
            text = ((variant.get("templateConfiguration") or {}).get("text") or {}).get("text")
            if text is not None:
                return text
        return None

    @staticmethod
    def _variant_model(prompt: Dict[str, Any]) -> Optional[str]:
        for variant in prompt.get("variants") or []:
            if variant.get("templateConfiguration"):
                return variant.get("modelId")
        return None

    def _matching_version(
        self, client, pid, template_text, model_id: Optional[str] = None
    ) -> Optional[str]:
        """The ARN of a published (non-DRAFT) version whose text is ``template_text``.

        Its ``modelId`` must also be ``model_id`` (a version published before the model was set is
        not reused, so a retry adds the model).
        """
        token = None
        while True:
            kwargs = {"promptIdentifier": pid, "maxResults": 100}
            if token:
                kwargs["nextToken"] = token
            resp = client.list_prompts(**kwargs)
            for summary in resp.get("promptSummaries", []):
                version = summary.get("version")
                if not version or version == "DRAFT":
                    continue
                prompt = client.get_prompt(promptIdentifier=pid, promptVersion=version)
                if self._variant_text(prompt) == template_text and (
                    self._variant_model(prompt) or None
                ) == (model_id or None):
                    return summary.get("arn") or prompt.get("arn")
            token = resp.get("nextToken")
            if not token:
                return None

    def _find_prompt(self, client, name):
        token = None
        while True:
            kwargs = {"maxResults": 100}
            if token:
                kwargs["nextToken"] = token
            resp = client.list_prompts(**kwargs)
            for summary in resp.get("promptSummaries", []):
                if summary.get("name") == name:
                    return summary["id"], summary.get("arn")
            token = resp.get("nextToken")
            if not token:
                break
        raise RuntimeError("[PySDK Error] prompt %s conflicted but was not found" % name)
