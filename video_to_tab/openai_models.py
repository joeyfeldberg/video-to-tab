"""Request settings shared by capo and fingering frame reviews."""

LUNA_MODEL = "gpt-6-luna"
DEFAULT_OPENAI_MODEL = LUNA_MODEL
DEFAULT_FINGERING_REVIEW_METHOD = "decisions"
LUNA_REASONING_EFFORT = "high"
LUNA_MAX_OUTPUT_TOKENS = 16_384
LUNA_READ_TIMEOUT_SECONDS = 180


def is_luna_model(model: str) -> bool:
    return model == LUNA_MODEL or model.startswith(f"{LUNA_MODEL}-")


def luna_request_options(model: str) -> dict:
    if not is_luna_model(model):
        return {}
    return {
        "reasoning": {"effort": LUNA_REASONING_EFFORT},
        "max_output_tokens": LUNA_MAX_OUTPUT_TOKENS,
    }


def fingering_request_options(model: str) -> dict:
    return luna_request_options(model) or {"max_output_tokens": 1400}


def setup_request_options(model: str) -> dict:
    options = luna_request_options(model)
    if options:
        return options
    options = {"max_output_tokens": 2600}
    if model.startswith("gpt-5"):
        options["reasoning"] = {"effort": "low"}
    return options
