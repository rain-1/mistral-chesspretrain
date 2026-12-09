"""The arithmetic coder: random streams with random distributions round-trip exactly."""

import random

import torch

from chesspretrain.evals.compression import (ArithmeticDecoder, ArithmeticEncoder, _scaled_counts)


def _random_distribution(rng, size=67):
    values = [rng.random() + 1e-9 for _ in range(size)]
    total = sum(values)
    return torch.tensor([value / total for value in values])


def test_round_trip_uniform():
    """A constant stream under a constant distribution: the simplest case."""
    probabilities = _random_distribution(random.Random(0))
    symbols = [42] * 100
    encoder = ArithmeticEncoder()
    for symbol in symbols:
        encoder.encode(symbol, probabilities)
    packed = encoder.finish()
    decoder = ArithmeticDecoder(packed)
    assert [decoder.decode(probabilities) for _ in symbols] == symbols


def test_round_trip_random_streams():
    """Random symbols under changing distributions: the model's use case."""
    rng = random.Random(1)
    for _ in range(20):
        probabilities = [_random_distribution(rng) for _ in range(50)]
        symbols = [rng.randrange(67) for _ in probabilities]
        encoder = ArithmeticEncoder()
        for symbol, distribution in zip(symbols, probabilities):
            encoder.encode(symbol, distribution)
        packed = encoder.finish()
        decoder = ArithmeticDecoder(packed)
        decoded = [decoder.decode(distribution) for distribution in probabilities]
        assert decoded == symbols


def test_coder_beats_uniform_on_likely_symbols():
    """A stream of the same likely symbol costs less than its uniform share of the bits."""
    probabilities = torch.tensor([0.5] + [0.5 / 66] * 66)
    encoder = ArithmeticEncoder()
    for _ in range(100):
        encoder.encode(0, probabilities)
    bits = 8 * len(encoder.finish())
    assert bits < 100 * torch.log2(torch.tensor(67.0)).item()


def test_scaled_counts_are_positive():
    counts, cumulative, total = _scaled_counts(torch.tensor([1.0] + [0.0] * 66))
    assert counts.min() >= 1
    assert cumulative[-1] == total
