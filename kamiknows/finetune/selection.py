"""Random selection of arXiv papers by primary category and submission date.

Used to build held-out lists: papers submitted after a model's training cutoff,
which neither the model's pretraining nor our fine-tuning has seen. Candidates
come from the arXiv API (``cat:<category> AND submittedDate:[...]``); a paper
counts for the group of its *primary* category only, so cross-lists are not
drawn twice. Proceedings and short papers are left out when the arXiv comment
or journal reference says so; papers whose comment gives no page count are kept.

Output layout of a selection run::

    candidates.jsonl   every paper the queries returned, with ``eligible`` and ``reason``
    selected.jsonl     the drawn papers, one record each
    manifest.json

and the id list (``--ids-file``), one versioned arXiv id per line, for ``parse.py``.
"""

from __future__ import annotations

import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from kamiknows.common import create_output_dir, write_jsonl, write_manifest
from kamiknows.parsing import ARXIV_API_URL, arxiv_get, normalize_arxiv_id, read_id_list

NAMESPACES = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
              "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}
PAGE_SIZE = 1000
EMPTY_PAGE_RETRIES = 3  # the arXiv API sometimes returns an empty page in the middle of a result set
PAGES_RE = re.compile(r"(\d+)\s*(?:pages?|pp\b)", re.I)
PROCEEDINGS_RE = re.compile(
    r"proceedings|conference|workshop|symposium|contribution to|presented at|talk (?:given|at)|poster|"
    r"\bPoS\b|EPJ Web Conf|J\. ?Phys\.? ?Conf\.? ?Ser", re.I)


def unversioned(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", normalize_arxiv_id(arxiv_id))


def parse_feed(xml_text: str) -> tuple[list[dict[str, Any]], int]:
    """Entries of one arXiv API page and the total number of results of the query."""
    root = ET.fromstring(xml_text)
    total = int(root.findtext("opensearch:totalResults", default="0", namespaces=NAMESPACES))
    entries = []
    for entry in root.findall("atom:entry", NAMESPACES):
        def text(tag: str) -> str:
            return " ".join(entry.findtext(tag, default="", namespaces=NAMESPACES).split())

        primary = entry.find("arxiv:primary_category", NAMESPACES)
        entries.append({
            "arxiv_id": normalize_arxiv_id(text("atom:id")),
            "title": text("atom:title"),
            "primary_category": primary.attrib.get("term", "") if primary is not None else "",
            "categories": [c.attrib.get("term", "") for c in entry.findall("atom:category", NAMESPACES)],
            "published": text("atom:published"),
            "comment": text("arxiv:comment"),
            "journal_ref": text("arxiv:journal_ref"),
        })
    return entries, total


def query_category(category: str, date_from: str, date_to: str, *, timeout_seconds: int) -> list[dict[str, Any]]:
    """All papers listed in ``category`` and submitted between the two dates (YYYYMMDD, inclusive)."""
    query = f"cat:{category} AND submittedDate:[{date_from}0000 TO {date_to}2359]"
    entries: list[dict[str, Any]] = []
    total, empty = None, 0
    while total is None or len(entries) < total:
        response = arxiv_get(ARXIV_API_URL, timeout=timeout_seconds, params={
            "search_query": query, "start": len(entries), "max_results": PAGE_SIZE,
            "sortBy": "submittedDate", "sortOrder": "ascending"})
        response.raise_for_status()
        page, total = parse_feed(response.text)
        if not page:
            empty += 1
            if empty > EMPTY_PAGE_RETRIES:
                raise RuntimeError(f"arXiv returned empty pages for {query} after {len(entries)} of {total}")
            continue
        empty = 0
        entries.extend(page)
        print(f"{category}: {len(entries)}/{total}", flush=True)
    return entries


def pages_from_comment(comment: str) -> int | None:
    match = PAGES_RE.search(comment or "")
    return int(match.group(1)) if match else None


def eligibility(entry: dict[str, Any], *, category: str, min_pages: int, excluded: set[str]) -> str | None:
    """None if the paper can be drawn for ``category``, otherwise the reason it cannot."""
    if entry["primary_category"] != category:
        return f"primary category {entry['primary_category']}"
    if unversioned(entry["arxiv_id"]) in excluded:
        return "in an excluded id list"
    if PROCEEDINGS_RE.search(f"{entry['comment']} {entry['journal_ref']}"):
        return "proceedings"
    pages = pages_from_comment(entry["comment"])
    if pages is not None and pages < min_pages:
        return f"{pages} pages"
    return None


def draw(candidates: dict[str, list[dict[str, Any]]], quotas: dict[str, int], seed: int) -> list[dict[str, Any]]:
    """``quotas[group]`` eligible papers of each group, drawn with one seeded generator in group order."""
    rng = random.Random(seed)
    selected = []
    for group, quota in quotas.items():
        pool = sorted((c for c in candidates[group] if c["eligible"]), key=lambda c: c["arxiv_id"])
        if len(pool) < quota:
            raise ValueError(f"{group}: {len(pool)} eligible papers, fewer than the {quota} requested")
        selected.extend({**c, "group": group} for c in sorted(rng.sample(pool, quota), key=lambda c: c["arxiv_id"]))
    return selected


def run_selection(*, quotas: dict[str, int], date_from: str, date_to: str, seed: int, min_pages: int,
                  exclude_files: list[Path], output_dir: Path, ids_file: Path,
                  timeout_seconds: int) -> dict[str, Any]:
    if Path(ids_file).exists():
        raise FileExistsError(f"id list already exists: {ids_file}")
    excluded = {unversioned(i) for path in exclude_files for i in read_id_list(path)}
    output_dir = create_output_dir(output_dir)
    candidates: dict[str, list[dict[str, Any]]] = {}
    for group in quotas:
        candidates[group] = []
        for entry in query_category(group, date_from, date_to, timeout_seconds=timeout_seconds):
            reason = eligibility(entry, category=group, min_pages=min_pages, excluded=excluded)
            candidates[group].append({**entry, "eligible": reason is None, "reason": reason})
    write_jsonl(output_dir / "candidates.jsonl",
                [{**c, "group": group} for group, rows in candidates.items() for c in rows])
    selected = draw(candidates, quotas, seed)
    write_jsonl(output_dir / "selected.jsonl", selected)
    header = (f"# {len(selected)} papers drawn at random (seed {seed}) by primary category "
              f"({', '.join(f'{g} {n}' for g, n in quotas.items())}), submitted {date_from}-{date_to}, "
              f"no proceedings, at least {min_pages} pages when the comment says.\n")
    Path(ids_file).write_text(header + "".join(f"{p['arxiv_id']}\n" for p in selected), encoding="utf-8")
    summary = {
        "candidates": {g: len(rows) for g, rows in candidates.items()},
        "eligible": {g: sum(r["eligible"] for r in rows) for g, rows in candidates.items()},
        "selected": len(selected),
    }
    write_manifest(output_dir, step="select_papers",
                   params={"quotas": quotas, "date_from": date_from, "date_to": date_to, "seed": seed,
                           "min_pages": min_pages, "ids_file": ids_file},
                   inputs={f"exclude_{i}": Path(p) for i, p in enumerate(exclude_files)}, summary=summary)
    return summary
