"""Perplexity of a causal language model on parsed papers.

The text of a paper is its title, abstract and body sections (headings included),
without back matter, and without front matter when the paper has body sections. It is scored
with a sliding window: windows of ``max_length`` tokens advance by ``stride``,
and every token after the first is predicted exactly once, with the tokens before
it in its window as context.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Iterator

from kamiknows.chunking import filter_backmatter
from kamiknows.common import create_output_dir, open_jsonl, read_json, read_jsonl, write_manifest

SKIPPED_HEADINGS = {"front matter"}


def paper_text(paper: dict[str, Any], sections: list[dict[str, Any]]) -> str:
    """Title, abstract and body sections of one parsed paper, as plain text.

    Front matter is dropped only when the paper has body sections: in letters
    without any \\section the parser files the whole body under it.
    """
    sections, _ = filter_backmatter(sections)
    front = [s for s in sections if str(s.get("heading") or "").strip().casefold() in SKIPPED_HEADINGS]
    if len(front) < len(sections):
        sections = [s for s in sections if s not in front]
    parts = [paper.get("title") or "", paper.get("abstract") or ""]
    for section in sections:
        parts.append(f"{section['heading']}\n\n{section['text']}")
    return "\n\n".join(part.strip() for part in parts if part.strip())


def load_papers(parsed_dir: Path) -> list[dict[str, Any]]:
    """The papers of a parse run with their text."""
    papers = []
    for paper in read_jsonl(Path(parsed_dir) / "papers.jsonl"):
        sections = read_json(Path(parsed_dir) / "papers" / paper["paper_id"] / "sections.json")
        papers.append({"paper_id": paper["paper_id"], "arxiv_id": paper["arxiv_id"],
                       "categories": paper.get("categories", []), "text": paper_text(paper, sections)})
    return papers


def windows(n_tokens: int, max_length: int, stride: int) -> Iterator[tuple[int, int, int]]:
    """(begin, end, first): a window of tokens begin..end-1 that scores tokens first..end-1."""
    if not 0 < stride < max_length:
        raise ValueError("stride must be between 1 and max_length - 1")
    scored = 1  # token 0 has no context
    for begin in range(0, n_tokens, stride):
        end = min(begin + max_length, n_tokens)
        if scored < end:
            yield begin, end, scored
            scored = end
        if end == n_tokens:
            break


def score_tokens(model: Callable, input_ids: list[int], max_length: int, stride: int,
                 device: str) -> tuple[float, int]:
    """Summed negative log-likelihood (nats) of the tokens and how many were scored."""
    import torch

    nll, count = 0.0, 0
    for begin, end, first in windows(len(input_ids), max_length, stride):
        ids = torch.tensor([input_ids[begin:end]], device=device)
        labels = ids.clone()
        labels[:, : first - begin] = -100  # context only
        with torch.no_grad():
            loss = model(input_ids=ids, labels=labels).loss
        nll += float(loss) * (end - first)
        count += end - first
    return nll, count


def _totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    nll = sum(row["nll"] for row in rows)
    tokens = sum(row["scored_tokens"] for row in rows)
    return {"papers": len(rows), "scored_tokens": tokens,
            "perplexity": math.exp(nll / tokens),
            "bits_per_byte": nll / math.log(2) / sum(row["bytes"] for row in rows)}


def run_perplexity(*, parsed_dirs: list[Path], model_path: str, output_dir: Path,
                   max_length: int, stride: int, device: str) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    corpora = {Path(d).name: load_papers(d) for d in parsed_dirs}
    output_dir = create_output_dir(output_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
    rows = []
    with open_jsonl(output_dir / "papers.jsonl") as write:
        for corpus, papers in corpora.items():
            for paper in papers:
                ids = tokenizer(paper["text"], add_special_tokens=False)["input_ids"]
                nll, count = score_tokens(model, ids, max_length, stride, device)
                row = {"corpus": corpus, "paper_id": paper["paper_id"], "arxiv_id": paper["arxiv_id"],
                       "categories": paper["categories"], "bytes": len(paper["text"].encode()),
                       "tokens": len(ids), "scored_tokens": count, "nll": nll,
                       "perplexity": math.exp(nll / count)}
                write(row)
                rows.append(row)
                print(f"{corpus} {paper['arxiv_id']}: {count} tokens, perplexity {row['perplexity']:.2f}",
                      flush=True)
    summary = {**_totals(rows),
               "by_corpus": {c: _totals([r for r in rows if r["corpus"] == c]) for c in corpora}}
    write_manifest(output_dir, step="perplexity",
                   params={"model": model_path, "max_length": max_length, "stride": stride,
                           "dtype": "bfloat16", "parsed_dirs": [str(d) for d in parsed_dirs]},
                   inputs={name: Path(d) / "papers.jsonl" for name, d in zip(corpora, parsed_dirs)},
                   summary=summary)
    return summary
