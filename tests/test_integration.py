"""The integration test: the whole suite on real held-out games (needs the download)."""

import pytest

pytest.importorskip("datasets")

from scripts.smoke import main  # noqa: E402  (scripts is not a package: run pytest from the repository root)


def test_smoke():
    results = main()
    # A random model: loss at chance, valid UCI and legality from the structure of the vocabulary alone
    import math

    assert results["loss"]["validation"]["loss"] == pytest.approx(math.log(67), abs=0.1)
    assert 0.0 <= results["legality"]["legal"] <= 1.0
    assert 0.0 <= results["valid_uci"]["free_play"]["valid_uci_rate"] <= 1.0
    # A random model compresses at chance: within a percent of the uniform bound (the coder's overhead)
    assert results["compression"]["model"]["bits"] <= results["compression"]["uniform"]["bits"] * 1.01
    assert results["openings"]["perplexity_whole_game"] > 0
