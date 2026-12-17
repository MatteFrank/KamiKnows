import math
from types import SimpleNamespace

import pytest

from kamiknows.finetune.perplexity import paper_text, score_tokens, windows


def test_windows_score_every_token_after_the_first_exactly_once():
    for n, length, stride in [(10, 4, 2), (3, 8, 4), (100, 16, 5), (1, 8, 4)]:
        spans = list(windows(n, length, stride))
        assert all(end - begin <= length and begin < first < end for begin, end, first in spans)
        assert [p for _, end, first in spans for p in range(first, end)] == list(range(1, n))


def test_windows_need_context_in_every_window():
    with pytest.raises(ValueError):
        list(windows(10, 4, 4))


def test_paper_text_drops_front_and_back_matter():
    sections = [{"section_id": "s1", "heading": "Front matter", "text": "=18pt footnote0"},
                {"section_id": "s2", "heading": "Introduction", "text": "Body."},
                {"section_id": "s3", "heading": "References", "text": "[1] A. Author"}]
    assert paper_text({"title": "T", "abstract": "A"}, sections) == "T\n\nA\n\nIntroduction\n\nBody."


def test_paper_text_keeps_front_matter_of_a_letter_without_sections():
    sections = [{"section_id": "s1", "heading": "Front matter", "text": "Whole letter."},
                {"section_id": "s2", "heading": "The CMS Collaboration", "text": "Authors"}]
    assert paper_text({"title": "T", "abstract": "A"}, sections) == "T\n\nA\n\nFront matter\n\nWhole letter."


def test_a_uniform_model_has_the_vocabulary_size_as_perplexity():
    torch = pytest.importorskip("torch")
    model = lambda input_ids, labels: SimpleNamespace(loss=torch.tensor(math.log(50.0)))
    nll, count = score_tokens(model, list(range(30)), max_length=8, stride=4, device="cpu")
    assert count == 29
    assert math.exp(nll / count) == pytest.approx(50.0)
