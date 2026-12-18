"""Tests for ONNX input-feed construction (token_type_ids compatibility)
and the tokenizers 0.x/1.x setup dispatch in ``_prepare_tokenizer``.

Uses a stub session so no onnxruntime model download is needed. The tokenizers
1.x path is exercised with fake ``Padding``/``Truncation`` classes because the
locked dev/CI environment (tokenizers 0.22.x) predates those classes.
"""

from __future__ import annotations

import numpy as np
import pytest

from memsearch.embeddings.onnx import OnnxEmbedding


class _StubEncoding:
    def __init__(self) -> None:
        self.ids = [1, 2, 3]
        self.attention_mask = [1, 1, 0]


class _StubTokenizer:
    def encode_batch(self, texts):
        return [_StubEncoding() for _ in texts]


class _LegacyTokenizer:
    """Mimics tokenizers < 1.0: enable_* methods, direct encode_batch."""

    def __init__(self) -> None:
        self.padding_kwargs: dict | None = None
        self.truncation_kwargs: dict | None = None

    def enable_padding(self, **kwargs) -> None:
        self.padding_kwargs = kwargs

    def enable_truncation(self, **kwargs) -> None:
        self.truncation_kwargs = kwargs

    def encode_batch(self, texts):
        return [_StubEncoding() for _ in texts]


class _CompiledSnapshot:
    """Stands in for the tokenizers >= 1.0 compiled tokenizer."""

    def __init__(self, owner) -> None:
        self.owner = owner

    def encode_batch(self, texts):
        return [_StubEncoding() for _ in texts]


class _ModernTokenizer:
    """Mimics tokenizers >= 1.0: settable padding/truncation + compile()."""

    def __init__(self) -> None:
        self.padding = None
        self.truncation = None
        self.compile_calls = 0

    def compile(self) -> _CompiledSnapshot:
        self.compile_calls += 1
        return _CompiledSnapshot(self)


class _StubSession:
    """Mimics ort.InferenceSession run(); records the feed it was given."""

    def __init__(self) -> None:
        self.last_feed: dict | None = None

    def run(self, _output_names, feed):
        self.last_feed = feed
        batch = len(feed["input_ids"])
        return [np.ones((batch, 4), dtype=np.float32)]


def _make(needs_token_type_ids: bool) -> tuple[OnnxEmbedding, _StubSession]:
    e = object.__new__(OnnxEmbedding)
    session = _StubSession()
    e._tokenizer = _StubTokenizer()
    e._encoder = e._tokenizer
    e._session = session
    e._output_names = ["dense_vecs"]
    e._has_dense_vecs = True
    e._needs_token_type_ids = needs_token_type_ids
    return e, session


def test_token_type_ids_fed_as_zeros_when_model_requires() -> None:
    e, session = _make(needs_token_type_ids=True)
    e._encode(["hello", "world"])
    assert session.last_feed is not None
    assert set(session.last_feed) == {"input_ids", "attention_mask", "token_type_ids"}
    tti = session.last_feed["token_type_ids"]
    assert tti.shape == session.last_feed["input_ids"].shape
    assert not tti.any()


def test_token_type_ids_omitted_when_model_does_not_declare_it() -> None:
    e, session = _make(needs_token_type_ids=False)
    e._encode(["hello"])
    assert session.last_feed is not None
    assert set(session.last_feed) == {"input_ids", "attention_mask"}


@pytest.mark.parametrize("default_dtype", [None, np.int32, np.int64])
@pytest.mark.parametrize("needs_token_type_ids", [False, True])
def test_input_arrays_are_int64(monkeypatch, default_dtype, needs_token_type_ids) -> None:
    """Cover native defaults and Windows NumPy 1.x's int32 default on every OS."""
    if default_dtype is not None:
        original_array = np.array

        def platform_array(values, dtype=None, **kwargs):
            return original_array(values, dtype=default_dtype if dtype is None else dtype, **kwargs)

        monkeypatch.setattr(np, "array", platform_array)

    e, session = _make(needs_token_type_ids=needs_token_type_ids)
    e._encode(["hello"])
    assert session.last_feed is not None
    for values in session.last_feed.values():
        assert values.dtype == np.int64
        assert values.shape == (1, 3)


class _FakePadding:
    """Stands in for tokenizers >= 1.0 Padding (absent on 0.x)."""

    def __init__(self, *, pad_id=0, pad_token="[PAD]", length=None, **_ignored) -> None:
        self.pad_id = pad_id
        self.pad_token = pad_token
        self.length = length


class _FakeTruncation:
    """Stands in for tokenizers >= 1.0 Truncation (absent on 0.x)."""

    def __init__(self, max_length=512, strategy="longest_first", direction="right") -> None:
        self.max_length = max_length
        self.strategy = strategy
        self.direction = direction


def test_prepare_tokenizer_uses_legacy_api_when_enable_padding_exists() -> None:
    tok = _LegacyTokenizer()
    encoder = OnnxEmbedding._prepare_tokenizer(tok)
    assert encoder is tok
    assert tok.padding_kwargs == {"pad_id": 1, "pad_token": "<pad>"}
    assert tok.truncation_kwargs == {"max_length": 8192}


def test_prepare_tokenizer_uses_property_api_and_compiles_once(monkeypatch) -> None:
    import tokenizers

    monkeypatch.setattr(tokenizers, "Padding", _FakePadding, raising=False)
    monkeypatch.setattr(tokenizers, "Truncation", _FakeTruncation, raising=False)
    tok = _ModernTokenizer()
    encoder = OnnxEmbedding._prepare_tokenizer(tok)
    assert isinstance(encoder, _CompiledSnapshot)
    assert tok.compile_calls == 1
    assert isinstance(tok.padding, _FakePadding)
    assert tok.padding.pad_id == 1
    assert tok.padding.pad_token == "<pad>"
    assert tok.padding.length is None  # batch-longest, like enable_padding default
    assert isinstance(tok.truncation, _FakeTruncation)
    assert tok.truncation.max_length == 8192
    assert tok.truncation.strategy == "longest_first"  # enable_truncation default kept
    assert tok.truncation.direction == "right"


def test_encode_batch_goes_through_prepared_encoder(monkeypatch) -> None:
    import tokenizers

    monkeypatch.setattr(tokenizers, "Padding", _FakePadding, raising=False)
    monkeypatch.setattr(tokenizers, "Truncation", _FakeTruncation, raising=False)
    tok = _ModernTokenizer()
    e, _session = _make(needs_token_type_ids=False)
    e._tokenizer = tok
    e._encoder = OnnxEmbedding._prepare_tokenizer(tok)
    encoded = e._encode(["hello"])
    assert len(encoded) == 1
