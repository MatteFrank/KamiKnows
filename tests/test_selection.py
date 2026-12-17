from types import SimpleNamespace

import pytest

from kamiknows.finetune import selection
from kamiknows.finetune.selection import draw, eligibility, pages_from_comment, parse_feed, run_selection

FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns="http://www.w3.org/2005/Atom">
  <opensearch:totalResults>{total}</opensearch:totalResults>
  {entries}
</feed>"""
ENTRY = """<entry>
  <id>http://arxiv.org/abs/{id}</id><title>Paper {id}</title>
  <category term="{primary}" scheme="http://arxiv.org/schemas/atom"/>
  <category term="hep-ph" scheme="http://arxiv.org/schemas/atom"/>
  <published>2026-02-01T00:00:00Z</published>
  <arxiv:comment>{comment}</arxiv:comment>
  <arxiv:primary_category term="{primary}"/>
</entry>"""


def feed(rows, total):
    return FEED.format(total=total, entries="".join(ENTRY.format(**row) for row in rows))


def entry(arxiv_id, primary="hep-ex", comment="", journal_ref=""):
    return {"arxiv_id": arxiv_id, "primary_category": primary, "comment": comment, "journal_ref": journal_ref}


def test_parse_feed_reads_primary_category_comment_and_total():
    entries, total = parse_feed(feed([{"id": "2601.00001v2", "primary": "hep-ex", "comment": "12 pages"}], 7))
    assert total == 7
    assert entries[0]["arxiv_id"] == "2601.00001v2"
    assert entries[0]["primary_category"] == "hep-ex"
    assert entries[0]["categories"] == ["hep-ex", "hep-ph"]
    assert entries[0]["comment"] == "12 pages"


def test_pages_from_comment():
    assert pages_from_comment("Submitted to JHEP, 34 pages, 12 figures") == 34
    assert pages_from_comment("3pp") == 3
    assert pages_from_comment("All figures at http://cms-results.web.cern.ch") is None


def test_eligibility_reasons():
    rules = {"category": "hep-ex", "min_pages": 4, "excluded": {"2601.00009"}}
    assert eligibility(entry("2601.00001v1", comment="20 pages"), **rules) is None
    assert eligibility(entry("2601.00001v1", comment="no page count"), **rules) is None
    assert eligibility(entry("2601.00002v1", primary="nucl-ex"), **rules) == "primary category nucl-ex"
    assert eligibility(entry("2601.00009v3"), **rules) == "in an excluded id list"
    assert eligibility(entry("2601.00003v1", comment="Proceedings of ICHEP 2026"), **rules) == "proceedings"
    assert eligibility(entry("2601.00004v1", journal_ref="PoS ICHEP2026 (2026) 123"), **rules) == "proceedings"
    assert eligibility(entry("2601.00005v1", comment="3 pages"), **rules) == "3 pages"


def test_draw_is_reproducible_and_takes_only_eligible_papers():
    candidates = {
        "hep-ex": [{"arxiv_id": f"2601.{i:05d}v1", "eligible": i % 2 == 0} for i in range(40)],
        "hep-ph": [{"arxiv_id": f"2602.{i:05d}v1", "eligible": True} for i in range(10)],
    }
    first = draw(candidates, {"hep-ex": 5, "hep-ph": 3}, seed=7)
    assert first == draw(candidates, {"hep-ex": 5, "hep-ph": 3}, seed=7)
    assert [p["group"] for p in first] == ["hep-ex"] * 5 + ["hep-ph"] * 3
    assert all(int(p["arxiv_id"][5:10]) % 2 == 0 for p in first[:5])
    with pytest.raises(ValueError):
        draw(candidates, {"hep-ph": 11}, seed=7)


def test_run_selection_pages_through_the_api_and_writes_the_id_list(tmp_path, monkeypatch):
    rows = [{"id": f"2601.{i:05d}v1", "primary": "hep-ex", "comment": "10 pages"} for i in range(5)]
    rows[0]["primary"] = "nucl-ex"
    rows[1]["comment"] = "Contribution to the proceedings of LHCP 2026"
    pages = [feed(rows[:3], 5), feed([], 5), feed(rows[3:], 5)]  # one spurious empty page
    requests = []

    def fake_get(url, **kwargs):
        requests.append(kwargs["params"]["start"])
        return SimpleNamespace(text=pages.pop(0), raise_for_status=lambda: None)

    monkeypatch.setattr(selection, "arxiv_get", fake_get)
    exclude = tmp_path / "corpus.txt"
    exclude.write_text("2601.00004v2\n")
    ids_file = tmp_path / "heldout.txt"
    summary = run_selection(quotas={"hep-ex": 2}, date_from="20260101", date_to="20261231", seed=1, min_pages=4,
                            exclude_files=[exclude], output_dir=tmp_path / "run", ids_file=ids_file,
                            timeout_seconds=5)
    assert requests == [0, 3, 3]
    assert summary == {"candidates": {"hep-ex": 5}, "eligible": {"hep-ex": 2}, "selected": 2}
    lines = ids_file.read_text().splitlines()
    assert lines[0].startswith("# 2 papers")
    assert lines[1:] == ["2601.00002v1", "2601.00003v1"]
    with pytest.raises(FileExistsError):
        run_selection(quotas={"hep-ex": 2}, date_from="20260101", date_to="20261231", seed=1, min_pages=4,
                      exclude_files=[], output_dir=tmp_path / "run2", ids_file=ids_file, timeout_seconds=5)
