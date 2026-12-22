from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, localcontext
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import re

TOKENIZER_ENV = "ACTIONSKETCH_PROMPT_TOKENIZER_DIR"
TOKENIZER_FILES = {
    "tokenizer.json": "be68475113d6c30e24247fa3f35bf328dad9c80c2f6fb04ced6e77077a0e6977",
    "tokenizer_config.json": "89ec85925800c40ca73c3f2d52d22c195b40bc61f779918598729b433372599b",
    "special_tokens_map.json": "e9f1f0f6fa133da3169ae69b1969c51cced047a900050893d7a0711c6bd063aa",
}
BODY_TOKENS = 126
MIN_FRACTIONAL_DIGITS = 6
_SEAL = object()
_PROBE = [
    "turn on the led\n-0.1234567890123456 0.0 1.0 0.2 -.3 1e-07 false",
    "move the object\nkeep the camera clear\nfalse 0 .05 3 1 -1 .02\nCALVIN 30Hz",
    "",
    "gripper cafe\n1e-08 true false",
]

_SCALAR_TEXT = re.compile(r"-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:e[+-]?[0-9]+)?")
SOURCE_ALIASES = {
    "CALVIN_ABC": "CALVIN",
}


class PromptBudgetError(ValueError):
    pass


class FrozenPromptTokenizer:
    def __init__(self, tokenizer, seal):
        if seal is not _SEAL:
            raise TypeError("Use load_frozen_prompt_tokenizer or bind_runtime_prompt_tokenizer")
        self.tokenizer = tokenizer

    def counts(self, texts):
        return [len(ids) for ids in self.tokenizer(list(texts)).input_ids]


@dataclass(frozen=True)
class BudgetedPrompt:
    text: str
    rendered_state: str
    body_tokens: int


def _stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=4)
def _load_sealed(directory, stamps):
    for name, digest in TOKENIZER_FILES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen prompt tokenizer file differs: {name}")
    from transformers import AutoTokenizer

    loaded = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False, use_fast=True)
    if not loaded.is_fast or len(loaded) != 126349:
        raise ValueError("Expected fast tokenizer vocabulary of size 126349")
    if tuple(_stamp(directory / name) for name in TOKENIZER_FILES) != stamps:
        raise ValueError("Prompt tokenizer changed during verification")
    return FrozenPromptTokenizer(loaded, _SEAL)


def load_frozen_prompt_tokenizer(path=None):
    from actionsketch.ckpt_io import stage_ckpt_for_load

    value = path if path is not None else os.environ.get(TOKENIZER_ENV)
    if not value:
        raise ValueError(f"Provide the tokenizer directory or set {TOKENIZER_ENV}")
    directory = stage_ckpt_for_load(Path(value).resolve(strict=True))
    return _load_sealed(directory, tuple(_stamp(directory / name) for name in TOKENIZER_FILES))


@lru_cache(maxsize=2)
def _configured_tokenizer(path):
    return load_frozen_prompt_tokenizer(path)


def bind_runtime_prompt_tokenizer(tokenizer, *, frozen_dir=None):
    path = frozen_dir if frozen_dir is not None else os.environ.get(TOKENIZER_ENV)
    if not path:
        path = getattr(tokenizer, "name_or_path", None)
    reference = _configured_tokenizer(os.fspath(path) if path is not None else None)
    return _bind_verified_runtime(tokenizer, reference)


@lru_cache(maxsize=4)
def _bind_verified_runtime(tokenizer, sealed):
    reference = sealed.tokenizer
    fields = (
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "padding_side",
        "truncation_side",
        "add_bos_token",
        "add_eos_token",
    )
    if (
        type(tokenizer) is not type(reference)
        or len(tokenizer) != len(reference)
        or any(getattr(tokenizer, field, None) != getattr(reference, field, None) for field in fields)
        or tokenizer.backend_tokenizer.to_str() != reference.backend_tokenizer.to_str()
        or tokenizer(_PROBE).input_ids != reference(_PROBE).input_ids
    ):
        raise ValueError("Runtime tokenizer differs from reference tokenizer")
    return FrozenPromptTokenizer(tokenizer, _SEAL)


def require_prompt_state7_text(text):
    if not isinstance(text, str):
        raise ValueError("Prompt requires explicit state7 text")
    slots = text.split(" ")
    if len(slots) != 7 or any(
        word != "false" and (not _SCALAR_TEXT.fullmatch(word) or not math.isfinite(float(word)))
        for word in slots
    ):
        raise ValueError("Prompt must have seven fixed physical slots with literal false for missing values")
    return text


def source_alias(source):
    if not isinstance(source, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", source):
        raise ValueError("Valid dataset identifier required for source/Hz text")
    return SOURCE_ALIASES.get(source, source)


def require_context_text(text, *, source=None):
    if text == "":
        return text
    prefix = source_alias(source) + " " if source is not None else r"[A-Za-z0-9_-]+(?: [A-Za-z0-9_-]+)* "
    pattern = (re.escape(prefix) if source is not None else prefix) + r"(?:[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?Hz|Hz unknown)"
    if not isinstance(text, str) or not re.fullmatch(pattern, text):
        raise ValueError("Invalid source/Hz context footer")
    return text


def _reduced_numbers(text):
    value = Decimal(text)
    places = max(0, -value.as_tuple().exponent)
    if places <= MIN_FRACTIONAL_DIGITS:
        return ()
    first_place = min(places - 1, max(24, MIN_FRACTIONAL_DIGITS))
    with localcontext() as context:
        context.prec = max(34, len(value.as_tuple().digits) + max(value.adjusted(), 0) + first_place + 2)
        reduced = []
        for places in range(first_place, MIN_FRACTIONAL_DIGITS - 1, -1):
            truncated = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_DOWN)
            fixed = format(truncated, "f")
            reduced.append(min((fixed, f"{truncated.normalize():e}"), key=len) if "e" in text else fixed)
        return tuple(dict.fromkeys(reduced))


def _render(task, state_text, context_text, count, source):
    if not isinstance(task, str) or "\x00" in task:
        raise ValueError("A task string is required")
    require_prompt_state7_text(state_text)
    suffix = "\n" + context_text if context_text else ""
    parts = state_text.split(" ")

    def packed(fields):
        state = " ".join(fields)
        full = task + "\n" + state + suffix
        return BudgetedPrompt(full, state, count([full])[0])

    def closer_fit(best, original, next_values, changed):
        if best.body_tokens == BODY_TOKENS:
            return best
        candidates = []
        for index, value in enumerate(next_values):
            if value is None or index == changed:
                continue
            alternative = list(original)
            alternative[index] = value
            candidates.append(" ".join(alternative))
        texts = [task + "\n" + state + suffix for state in candidates]
        for text, state, length in zip(texts, candidates, count(texts) if texts else ()):
            if best.body_tokens < length <= BODY_TOKENS:
                best = BudgetedPrompt(text, state, length)
        return best

    result = packed(parts)
    if result.body_tokens <= BODY_TOKENS:
        return result
    variants = [iter(()) if field == "false" else iter(_reduced_numbers(field)) for field in parts]
    next_values = [next(variant, None) for variant in variants[:6]]
    for width in variants[6]:
        original = list(parts)
        parts[6] = width
        result = packed(parts)
        if result.body_tokens <= BODY_TOKENS:
            return closer_fit(result, original, next_values, 6)

    per_field = count(parts[:6])
    removed = [0] * 6
    while any(value is not None for value in next_values):
        axis = max(
            (i for i, value in enumerate(next_values) if value is not None),
            key=lambda i: (per_field[i], -removed[i], -i),
        )
        original = list(parts)
        parts[axis] = next_values[axis]
        result = packed(parts)
        if result.body_tokens <= BODY_TOKENS:
            return closer_fit(result, original, next_values, axis)
        next_values[axis] = next(variants[axis], None)
        per_field[axis] = count([parts[axis]])[0]
        removed[axis] += 1
    raise PromptBudgetError(
        f"{source} task and seven state fields exceed {BODY_TOKENS} tokens after decimal reductions ({result.body_tokens})"
    )


def _bound_tokenizer(tokenizer):
    if tokenizer is None:
        tokenizer = _configured_tokenizer(os.environ.get(TOKENIZER_ENV))
    if not isinstance(tokenizer, FrozenPromptTokenizer):
        raise TypeError("A verified prompt tokenizer is required")
    return tokenizer


def render_budgeted_prompt(task, state_text, *, source, context_text, tokenizer=None):
    require_context_text(context_text, source=source)
    return _render(task, state_text, context_text, _bound_tokenizer(tokenizer).counts, source)


def render_state_free_prompt(task, *, source, context_text, tokenizer=None):
    require_context_text(context_text, source=source)
    if not isinstance(task, str) or "\x00" in task:
        raise ValueError("A task string is required")
    text = task + ("\n" + context_text if context_text else "")
    if _bound_tokenizer(tokenizer).counts([text])[0] > BODY_TOKENS:
        raise PromptBudgetError(f"{source} task and context exceed {BODY_TOKENS} tokens without state")
    return text
