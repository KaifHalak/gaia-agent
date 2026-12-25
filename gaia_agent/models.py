"""
The model that the agent uses, with logging and quota handling added.

The free tier has two limits, and we treat them differently:
    requests per minute  -> temporary, so we wait and try again
    requests per day     -> waiting does not help, so we stop the run and resume it later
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

# LiteLLM model names look like gemini/<model name> or openrouter/<company>/<model name>
GEMINI_PREFIX = "gemini"
OPENROUTER_PREFIX = "openrouter"

MODEL_ATTEMPTS = 4  # the first request plus 3 retries
EMPTY_REPLY_ATTEMPTS = 4  # how often we ask when the reply is empty or broken

# Gemini tried to use its own kind of tool call, which we do not offer, and it went wrong.
# LiteLLM reports this as an error. For us it is the same as an empty reply.
BROKEN_REPLY_SIGN = "MALFORMED_"
CHARACTERS_PER_TOKEN = 4  # rough average, used when Gemini does not tell us the real number

# Signs in an error message that the server is busy for a moment
TEMPORARY_ERROR_SIGNS = ["503", "unavailable", "overloaded"]


# Signs in an error message that the paid credits are used up (HTTP error 402)
NO_CREDITS_PATTERN = r"\b402\b.*(payment|credit|billing|balance)|payment required"


# =====================================================================
# Reading errors
# =====================================================================

class DailyQuotaReachedError(Exception):
    """The requests for today, or the paid credits, are used up."""


class SpendingLimitReachedError(DailyQuotaReachedError):
    """Our own spending limit is reached. The run stops in the same way as for the quota."""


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


def is_daily_quota_text(text):
    """Returns True if the message is about the daily limit (Gemini's quota id has "PerDay").

    Empty credits count as well: in both cases the run must stop, and can be resumed later.
    """
    if re.search(NO_CREDITS_PATTERN, text, flags=re.IGNORECASE | re.DOTALL):
        return True

    compact_text = text.lower().replace(" ", "").replace("_", "").replace("-", "")
    is_about_limits = any(
        sign in compact_text for sign in ["429", "quota", "ratelimit", "resourceexhausted"]
    )

    return is_about_limits and "perday" in compact_text


def is_daily_quota_error(error):
    """Returns True if this error, or one of its causes, means the daily quota is used up."""
    for chained_error in describe_error_chain(error):
        if isinstance(chained_error, DailyQuotaReachedError):
            return True
        if is_daily_quota_text(str(chained_error)):
            return True

    return False


def is_temporary_error(error):
    """Returns True if trying the same request again can work."""
    if is_daily_quota_error(error):
        return False
    if is_rate_limit_error(error):
        return True

    message = str(error).lower()

    return any(sign in message for sign in TEMPORARY_ERROR_SIGNS)


def find_finish_reason(reply):
    """Find out why the model stopped writing, ie STOP, MAX_TOKENS or SAFETY.

    Returns:
        The reason (str), or None when it is not known.
    """
    choices = getattr(reply.raw, "choices", None)
    if not choices:
        return None

    # LiteLLM translates the reason into its own words. Gemini's own word says more.
    extra_fields = getattr(choices[0], "provider_specific_fields", None) or {}

    return extra_fields.get("native_finish_reason") or getattr(choices[0], "finish_reason", None)


# =====================================================================
# Asking a question outside the agent loop
# =====================================================================

def ask_about_image(model, question, image_path):
    """Ask the thinking model a question about an image file.

    Returns:
        The reply (str).
    """
    with Image.open(image_path) as image_file:
        image = image_file.convert("RGB")  # this also reads the whole file before it closes

    content = [{"type": "text", "text": question}, {"type": "image", "image": image}]
    messages = [ChatMessage(role=MessageRole.USER, content=content)]

    previous_purpose = getattr(model, "purpose", "agent")
    model.purpose = "media"
    try:
        reply = model.generate(messages)
    finally:
        model.purpose = previous_purpose

    return reply.content or ""


def ask_model(model, prompt, purpose):
    """Send one prompt to the model (used to check and to format an answer).

    Returns:
        The reply (str). Empty if the model returned nothing.
    """
    message = ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": prompt}])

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
    """Work out how to reach a model: through OpenRouter, or straight at Gemini.

    Returns:
        A dict of settings for the LiteLLMModel.
    """
    if spending.find_account(model_id) == spending.GEMINI:
        return {
            "model_id": f"{GEMINI_PREFIX}/{model_id}",
            "api_key": config.GEMINI_API_KEY,
            "requests_per_minute": config.MAX_REQUESTS_PER_MINUTE,
        }

    # Many companies host the same model on OpenRouter, some for 20 times the price of others.
    # So we refuse every host that costs more than the price in our own list.
    input_price, output_price = spending.find_price(model_id)
    host_rules = {
        "max_price": {"prompt": input_price, "completion": output_price},
        "require_parameters": True,  # only hosts that stop at </code> when we ask for it
    }

    return {
        "model_id": f"{OPENROUTER_PREFIX}/{model_id}",
        "api_key": config.OPENROUTER_API_KEY,
        "requests_per_minute": config.OPENROUTER_REQUESTS_PER_MINUTE,
        "extra_body": {"provider": host_rules},
    }


# =====================================================================
# The logged model
# =====================================================================

class LoggedModel(LiteLLMModel):
    """A LiteLLMModel that logs every call and counts requests and tokens."""

    def __init__(self, model_id, log_event, **model_settings):
        """Create the model.

        log_event is a function that takes an event type and named details, and writes them
        to the run log.
        """
        self.log_event = log_event
        self.purpose = "agent"
        self.request_count = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.retry_count = 0
        self.daily_quota_reached = False

        super().__init__(**make_connection_settings(model_id), **model_settings)

        self.max_reply_tokens = config.MAX_REPLY_TOKENS
        if spending.find_account(model_id) == spending.OPENROUTER:
            self.max_reply_tokens = config.OPENROUTER_MAX_REPLY_TOKENS

        # smolagents retries every rate limit. Retrying the DAILY limit only wastes minutes.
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

    def wait_for_turn(self):
        """Wait so that we stay under the requests per minute. Used by the media tool."""
        self._apply_rate_limit()

    def check_spending(self):
        """Stop before a request is sent when the spending limit is reached."""
        if spending.is_limit_reached(self.model_id):
            self.daily_quota_reached = True
            raise SpendingLimitReachedError("The spending limit of this project is reached")

    def count_request(self, input_tokens, output_tokens, model_id=None):
        """Add one request to the totals of this attempt. model_id is only for another model."""
        self.request_count += 1
        self.input_tokens += input_tokens or 0
        self.output_tokens += output_tokens or 0
        spending.add_spending(model_id or self.model_id, input_tokens or 0, output_tokens or 0)

    def generate(self, messages, stop_sequences=None, response_format=None,
                 tools_to_call_from=None, **extra_arguments):
        """Get a reply from the model. An empty or broken reply is asked for again.

        Gemini sometimes sends back nothing. Without this, that would cost the agent a step.

        Returns:
            The reply of the model (ChatMessage). Its text is "" when every attempt was empty.

        Raises:
            DailyQuotaReachedError: when the free requests for today are used up.
        """
        # Only the agent's own steps are limited. The other requests ask for a short reply anyway.
        is_agent_step = self.purpose == "agent"
        max_reply_tokens = self.max_reply_tokens

        for _ in range(EMPTY_REPLY_ATTEMPTS):
            if is_agent_step:
                extra_arguments["max_tokens"] = max_reply_tokens

            try:
                reply = self.send_request(
                    messages,
                    stop_sequences=stop_sequences,
                    response_format=response_format,
                    tools_to_call_from=tools_to_call_from,
                    **extra_arguments,
                )
            except Exception as error:
                if BROKEN_REPLY_SIGN not in str(error):
                    raise
                reply = ChatMessage(role=MessageRole.ASSISTANT, content=None)
                continue  # ask again, with the same limit

            if reply.content or reply.tool_calls:
                if is_agent_step:
                    self.remove_imagined_text(reply)
                return reply

            # The thinking may have used up the whole limit, so the next try gets more room.
            max_reply_tokens *= 2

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
            # A broken reply still had to read our messages, so we count an estimate for that.
            input_tokens = 0
            if BROKEN_REPLY_SIGN in str(error):
                input_tokens = len(describe_messages(messages)) // CHARACTERS_PER_TOKEN
            self.count_request(input_tokens, 0)
            self.log_call(messages, None, None, start_time, str(error))
            if is_daily_quota_error(error):
                self.daily_quota_reached = True
                raise DailyQuotaReachedError(str(error)) from error
            raise

        usage = reply.token_usage
        input_tokens = usage.input_tokens if usage else 0
        output_tokens = usage.output_tokens if usage else 0
        self.count_request(input_tokens, output_tokens)
        self.log_call(messages, reply.content, usage, start_time, None, find_finish_reason(reply))

        return reply

    def log_call(self, messages, output, usage, start_time, error, finish_reason=None):
        """Write one model_call event."""
        self.log_event(
            "model_call",
            model=self.model_id,
            purpose=self.purpose,
            input=describe_messages(messages),
            output=output,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            duration_seconds=round(time.time() - start_time, 2),
            retries=self.retry_count,
            finish_reason=finish_reason,
            error=error,
        )
