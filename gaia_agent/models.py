"""
The model that the agent uses, with logging, costs and limits added.

A failed request can mean two things, and we treat them differently:
    a busy server or too many requests  -> temporary, so we wait and try again
    no credits left                     -> waiting does not help, so we stop and resume later
"""

import re
import time

from PIL import Image
from smolagents import ChatMessage, LiteLLMModel, MessageRole
from smolagents.models import is_rate_limit_error

from gaia_agent import checks, config, spending


# =====================================================================
# Settings
# =====================================================================

OPENROUTER_PREFIX = "openrouter"  # LiteLLM model names look like openrouter/<company>/<model>

MODEL_ATTEMPTS = 4  # the first request plus 3 retries
EMPTY_REPLY_ATTEMPTS = 2  # how often we ask when the reply is empty

# Signs in an error message that the server is busy for a moment
TEMPORARY_ERROR_SIGNS = ["502", "503", "unavailable", "overloaded"]

# OpenRouter reserves money for every request that is still running. With many at once it can refuse
# a new one although there are credits left. That passes by itself, so we wait and try again.
RESERVED_CREDITS_SIGN = "in-flight requests"

# Signs in an error message that the paid credits are used up (HTTP error 402)
NO_CREDITS_PATTERN = r"\b402\b.*(payment|credit|billing|balance)|payment required|insufficient credits"


# =====================================================================
# Reading errors
# =====================================================================

class CreditsUsedUpError(Exception):
    """The paid credits are used up."""


class SpendingLimitReachedError(CreditsUsedUpError):
    """Our own spending limit is reached. The run stops in the same way as without credits."""


def describe_error_chain(error):
    """Collect an error together with the errors that caused it.

    smolagents wraps a failed model call inside its own error, so the real message can be one
    or two levels down.

    Returns:
        A list of errors, the outer one first.
    """
    errors = []
    while error is not None and error not in errors:
        errors.append(error)
        error = error.__cause__ or error.__context__

    return errors


def is_out_of_credits(error):
    """Returns True if this error, or one of its causes, means that no request can be paid for."""
    for chained_error in describe_error_chain(error):
        if isinstance(chained_error, CreditsUsedUpError):
            return True
        if RESERVED_CREDITS_SIGN in str(chained_error):
            return False
        if re.search(NO_CREDITS_PATTERN, str(chained_error), flags=re.IGNORECASE | re.DOTALL):
            return True

    return False


def is_temporary_error(error):
    """Returns True if trying the same request again can work."""
    if is_out_of_credits(error):
        return False
    if is_rate_limit_error(error):
        return True

    message = str(error).lower()
    if RESERVED_CREDITS_SIGN in message:
        return True

    return any(sign in message for sign in TEMPORARY_ERROR_SIGNS)


def find_finish_reason(reply):
    """Find out why the model stopped writing, ie "stop" or "length".

    Returns:
        The reason (str), or None when it is not known.
    """
    choices = getattr(reply.raw, "choices", None)
    if not choices:
        return None

    return getattr(choices[0], "finish_reason", None)


def find_reported_cost(reply):
    """Find what OpenRouter says it charged for this reply.

    Returns:
        The cost in US dollars (float), or None when the reply does not say.
    """
    usage = getattr(reply.raw, "usage", None)
    cost = getattr(usage, "cost", None)
    if cost is None:
        return None

    return float(cost)


# =====================================================================
# Asking a question outside the agent loop
# =====================================================================

def load_image(image_path):
    """Returns an image file as an RGB image."""
    with Image.open(image_path) as image_file:
        return image_file.convert("RGB")  # this also reads the whole file before it closes


def ask_model(model, prompt, purpose, images=()):
    """Send one request to the model, outside the agent loop.

    Returns:
        The reply (str). Empty if the model returned nothing.
    """
    content = [{"type": "text", "text": prompt}]
    for image in images:
        content.append({"type": "image", "image": image})
    message = ChatMessage(role=MessageRole.USER, content=content)

    # The purpose only matters for the log. Other calls come from the agent loop.
    previous_purpose = getattr(model, "purpose", "agent")
    model.purpose = purpose
    try:
        reply = model.generate([message])
    finally:
        model.purpose = previous_purpose

    return reply.content or ""


def describe_messages(messages):
    """Turn the list of messages into one readable text for the log.

    Returns:
        A str with one "role: text" block per message. Images are written as [image].
    """
    blocks = []
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role")
            content = message.get("content")
        else:
            role = message.role
            content = message.content

        if isinstance(content, list):
            parts = [part.get("text", f"[{part.get('type')}]") for part in content]
            content = "\n".join(parts)

        role_name = getattr(role, "value", role)
        blocks.append(f"{role_name}: {content}")

    return "\n\n".join(blocks)


def make_connection_settings(model_id):
    """Work out how to ask OpenRouter for this model.

    Returns:
        A dict of settings for the LiteLLMModel.
    """
    # Many companies host the same model, some for 20 times the price of others. So we refuse
    # every host that costs more than the price in our own list.
    input_price, output_price = config.MODEL_MAX_PRICES_USD.get(
        model_id, spending.find_price(model_id)
    )
    extra_body = {
        "provider": {
            "max_price": {"prompt": input_price, "completion": output_price},
            "require_parameters": True,  # only hosts that stop at </code> when we ask for it
        },
        "usage": {"include": True},  # the reply then says what it cost
    }
    effort = config.REASONING_EFFORT.get(model_id)
    if effort is not None:
        extra_body["reasoning"] = {"effort": effort}

    return {
        "model_id": f"{OPENROUTER_PREFIX}/{model_id}",
        "api_key": config.OPENROUTER_API_KEY,
        "requests_per_minute": config.OPENROUTER_REQUESTS_PER_MINUTE,
        "timeout": config.REQUEST_TIMEOUT_SECONDS,
        "extra_body": extra_body,
    }


# =====================================================================
# The logged model
# =====================================================================

class LoggedModel(LiteLLMModel):
    """A LiteLLMModel that logs every call and counts requests, tokens and cost."""

    def __init__(self, model_id, log_event, run_id=None):
        """Create the model.

        log_event is a function that takes an event type and named details, and writes them
        to the run log. The cost of every request is added to the run with run_id.
        """
        self.log_event = log_event
        self.run_id = run_id
        self.purpose = "agent"
        self.request_count = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.retry_count = 0
        self.is_out_of_credits = False

        super().__init__(**make_connection_settings(model_id))

        # smolagents retries every rate limit. Retrying without credits only wastes minutes.
        self.retryer.retry_predicate = self.should_retry
        self.retryer.max_attempts = MODEL_ATTEMPTS

    def should_retry(self, error):
        """Called by smolagents after a failed request.

        Returns:
            True if the request should be sent again.
        """
        is_temporary = is_temporary_error(error)
        if is_temporary:
            self.retry_count += 1

        return is_temporary

    def check_spending(self):
        """Stop before a request is sent when the spending limit is reached."""
        if spending.is_limit_reached(self.model_id):
            self.is_out_of_credits = True
            raise SpendingLimitReachedError("The spending limit of this project is reached")

    def count_request(self, input_tokens, output_tokens, model_id=None, cost_usd=None):
        """Add one request to the totals of this attempt.

        model_id is only for another model (the media model). cost_usd is what the service says
        it charged. Without it, the cost is estimated from the price list.

        Returns:
            The cost of this request in US dollars (float).
        """
        model_id = model_id or self.model_id
        if cost_usd is None:
            cost_usd = spending.estimate_cost(model_id, input_tokens or 0, output_tokens or 0)

        self.request_count += 1
        self.input_tokens += input_tokens or 0
        self.output_tokens += output_tokens or 0
        self.cost_usd += cost_usd
        spending.add_spending(model_id, cost_usd, self.run_id)

        return cost_usd

    def generate(self, messages, stop_sequences=None, response_format=None,
                 tools_to_call_from=None, **extra_arguments):
        """Get a reply from the model. An empty reply is asked for once more.

        Returns:
            The reply of the model (ChatMessage). Its text is "" when every attempt was empty.

        Raises:
            CreditsUsedUpError: when no request can be paid for.
        """
        extra_arguments["max_tokens"] = config.MAX_REPLY_TOKENS

        for _ in range(EMPTY_REPLY_ATTEMPTS):
            reply = self.send_request(
                messages,
                stop_sequences=stop_sequences,
                response_format=response_format,
                tools_to_call_from=tools_to_call_from,
                **extra_arguments,
            )
            if reply.content or reply.tool_calls:
                # Only the agent's own steps hold code that the model may have carried on after.
                if self.purpose == "agent":
                    self.remove_imagined_text(reply)
                return reply

        reply.content = ""  # smolagents crashes on None, but understands an empty text

        return reply

    def remove_imagined_text(self, reply):
        """Cut what the model wrote after its code. The full reply is already in the log."""
        if not isinstance(reply.content, str):
            return

        shorter_text = checks.cut_imagined_text(reply.content)
        removed_count = len(reply.content) - len(shorter_text)
        if removed_count > 0:
            self.log_event("reply_cut", removed_characters=removed_count)
            reply.content = shorter_text

    def send_request(self, messages, **arguments):
        """Send ONE request to the model, and log what happened.

        Returns:
            The reply of the model (ChatMessage).
        """
        self.check_spending()

        start_time = time.time()
        self.retry_count = 0

        try:
            reply = super().generate(messages, **arguments)
        except Exception as error:
            cost_usd = self.count_request(0, 0)
            self.log_call(messages, None, None, cost_usd, start_time, str(error))
            if is_out_of_credits(error):
                self.is_out_of_credits = True
                raise CreditsUsedUpError(str(error)) from error
            raise

        usage = reply.token_usage
        input_tokens = usage.input_tokens if usage else 0
        output_tokens = usage.output_tokens if usage else 0
        cost_usd = self.count_request(
            input_tokens, output_tokens, cost_usd=find_reported_cost(reply)
        )
        self.log_call(messages, reply.content, usage, cost_usd, start_time, None,
                      find_finish_reason(reply))

        return reply

    def log_call(self, messages, output, usage, cost_usd, start_time, error, finish_reason=None):
        """Write one model_call event."""
        self.log_event(
            "model_call",
            model=self.model_id,
            purpose=self.purpose,
            input=describe_messages(messages),
            output=output,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            cost_usd=cost_usd,
            duration_seconds=round(time.time() - start_time, 2),
            retries=self.retry_count,
            finish_reason=finish_reason,
            error=error,
        )
