"""Tests for the reranker's tokenizers 0.x/1.x pair-encoder compatibility.

tokenizers 1.0.0 removed ``enable_truncation``/``no_padding`` and moved
encoding to a compiled snapshot whose ``encode()`` takes the pair as a tuple.
Uses stub tokenizers so no model download is needed; the 1.x path is exercised
with fake ``Truncation`` because the locked dev/CI environment (tokenizers
0.22.x) predates that class.
"""

from __future__ import annotations

from typing import ClassVar

from memsearch.reranker import _MAX_RERANK_TOKENS, _make_pair_encoder


class _StubEncoding:
    ids: ClassVar[list[int]] = [1, 2, 3]
    attention_mask: ClassVar[list[int]] = [1, 1, 1]
    type_ids: ClassVar[list[int]] = [0, 0, 0]


class _LegacyTokenizer:
    """Mimics tokenizers < 1.0: enable_*/no_* methods, positional pair encode."""

    def __init__(self) -> None:
        self.truncation_kwargs: dict | None = None
        self.no_padding_called = False

    def enable_truncation(self, **kwargs) -> None:
        self.truncation_kwargs = kwargs

    def no_padding(self) -> None:
        self.no_padding_called = True

    def encode(self, text, pair=None) -> _StubEncoding:
        assert pair is not None, "pair must be passed positionally on 0.x"
        return _StubEncoding()


class _ModernTokenizer:
    """Mimics tokenizers >= 1.0: settable properties + compiled encode."""

    def __init__(self) -> None:
        self.padding = "unset"
        self.truncation = None
        self.compile_calls = 0

    def compile(self) -> _ModernTokenizer:
        self.compile_calls += 1
        return self

    def encode(self, sequence) -> _StubEncoding:
        assert isinstance(sequence, tuple) and len(sequence) == 2, "1.x takes the pair as one tuple"
        return _StubEncoding()


class _FakeTruncation:
    """Stands in for tokenizers >= 1.0 Truncation (absent on 0.x)."""

    def __init__(self, max_length=512, strategy="longest_first", direction="right") -> None:
        self.max_length = max_length
        self.strategy = strategy
        self.direction = direction


def test_pair_encoder_legacy_api() -> None:
    tok = _LegacyTokenizer()
    encoder = _make_pair_encoder(tok)
    assert tok.truncation_kwargs == {"max_length": _MAX_RERANK_TOKENS}
    assert tok.no_padding_called
    assert encoder(("query", "content")).ids == _StubEncoding.ids


def test_pair_encoder_modern_api(monkeypatch) -> None:
    import tokenizers

    monkeypatch.setattr(tokenizers, "Truncation", _FakeTruncation, raising=False)
    tok = _ModernTokenizer()
    encoder = _make_pair_encoder(tok)
    assert tok.compile_calls == 1
    assert isinstance(tok.truncation, _FakeTruncation)
    assert tok.truncation.max_length == _MAX_RERANK_TOKENS
    assert tok.truncation.strategy == "longest_first"  # enable_truncation default kept
    assert tok.padding is None  # no_padding() equivalent
    assert encoder(("query", "content")).ids == _StubEncoding.ids
