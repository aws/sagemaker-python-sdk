"""SageMaker RFT SDK - Integration library for multi-turn RL training platform.

Strands + AgentCore with the inference proxy::

    from sagemaker.train.rft import get_inference_proxy, sagemaker_rft_handler

    @app.entrypoint
    @sagemaker_rft_handler
    def invoke_agent(payload):
        proxy = get_inference_proxy()  # token, trajectory headers and inference params
        model = OpenAIModel(
            model_id=proxy.model_id,
            client_args={"api_key": proxy.api_key, "base_url": proxy.base_url},
        )
        result = Agent(model=model, tools=[...])(payload["prompt"])
        return {"reward": compute_reward(result)}

Strands + AgentCore::

    from sagemaker.train.rft import sagemaker_rft_handler, RolloutFeedbackClient
    from sagemaker.train.rft.adapters.strands import wrap_model

    model = wrap_model(OpenAIModel(...))

    @app.entrypoint
    @sagemaker_rft_handler
    async def invoke_agent(payload):
        result = await agent.invoke_async(payload["instance"])
        return result

Strands Standalone::

    from sagemaker.train.rft import set_rollout_context, RolloutFeedbackClient
    from sagemaker.train.rft.adapters.strands import wrap_model

    model = wrap_model(model)

    @app.post("/rollout")
    def rollout(request):
        set_rollout_context(request.metadata, request.inference_params)
        result = agent(request.instance)
        RolloutFeedbackClient(request.metadata).report_complete(reward)

Custom Integration::

    from sagemaker.train.rft import make_inference_headers, RolloutFeedbackClient

    @app.post("/rollout")
    def handle(request):
        headers = make_inference_headers(request.metadata)
        client = OpenAI(base_url=endpoint, default_headers=headers)
        result = my_agent.run(request.instance, client)
        RolloutFeedbackClient(request.metadata).report_complete(
            reward, stop_reason="agent_done", diagnostics={"num_turns": result.num_turns}
        )

Error reporting: ``sagemaker_rft_handler`` and ``RolloutFeedbackClient.report_error``
send the error text (e.g. ``str(exception)``) to the RFT Runtime Service as
``ErrorMessage``. The service models it as sensitive and stores it encrypted
under the job's KMS key. To keep it on the host, use
``@sagemaker_rft_handler(send_error_message=False)`` or
``report_error(..., send_error_message=False)``.
"""

from __future__ import absolute_import

from sagemaker.train.rft.headers import make_inference_headers, get_inference_headers
from sagemaker.train.rft.feedback import RolloutFeedbackClient, RolloutFeedbackHTTPError
from sagemaker.train.rft.models import RolloutMetadata, RolloutRequest, InferenceParams
from sagemaker.train.rft.decorators import sagemaker_rft_handler
from sagemaker.train.rft.proxy import get_inference_proxy
from sagemaker.train.rft.context import (
    set_rollout_context,
    clear_rollout_context,
    get_inference_params,
)

__all__ = [
    "make_inference_headers",
    "get_inference_headers",
    "RolloutFeedbackClient",
    "RolloutFeedbackHTTPError",
    "RolloutMetadata",
    "RolloutRequest",
    "InferenceParams",
    "sagemaker_rft_handler",
    "set_rollout_context",
    "clear_rollout_context",
    "get_inference_params",
    "get_inference_proxy",
]

__version__ = "0.1.0"
