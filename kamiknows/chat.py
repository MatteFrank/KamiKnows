"""Interactive chat: retrieval + grounded generation for questions typed in the terminal.

Each question is answered independently (previous turns are not in the
prompt), with the same retrieval and prompts as steps 3 and 4. With
``solver``, a question whose passages include digitized plots is first
planned and computed on the plot data, as in ``generate.py --solver``; the
plan and the computed numbers are printed so every number can be traced.

Output: ``turns.jsonl`` (one record per question, written as it is answered)
and a manifest with the session parameters.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kamiknows.common import create_output_dir, open_jsonl, read_jsonl, read_manifest, utc_now, write_manifest
from kamiknows.generation import answer_question, check_model, check_plot_links, digitized_catalog
from kamiknows.retrieval import build_index, retrieve

EXIT_COMMANDS = {"/exit", "/quit", "exit", "quit"}


def print_solver(answer: dict[str, Any]) -> None:
    """Show what the solver did, so a computed number can be traced to its plan."""
    solver = answer["solver"]
    if solver["status"] == "not_applicable":
        return
    print(f"Solver: {solver['status']} after {len(solver.get('attempts', []))} plan(s)"
          + (f" ({solver['reason']})" if solver.get("reason") else ""))
    if solver.get("plan") and "steps" in solver["plan"]:
        print("Plan: " + json.dumps(solver["plan"], ensure_ascii=False))
    if answer.get("computed_passage"):
        passage = answer["computed_passage"]
        print(f"[{passage['label']}] {passage['text']}")


def print_answer(answer: dict[str, Any], passages: list[dict[str, Any]]) -> None:
    print(f"Answer: {answer['answer']}")
    computed = [answer["computed_passage"]] if answer.get("computed_passage") else []
    cited = [p for p in [*passages, *computed] if p["label"] in answer["citation_validation"]["valid_labels"]]
    if cited:
        print("Sources: " + "; ".join(f"[{p['label']}] {p['arxiv_id']} / {p['section_heading']}" for p in cited))
    print(f"Status: {answer['answer_status']}; citations: {answer['citation_validation']['status']}"
          + (f"; warnings: {', '.join(answer['warnings'])}" if answer["warnings"] else ""))


def run_chat(
    *,
    dataset_dir: Path,
    retriever: str,
    embedding_model: str,
    device: str,
    top_k: int,
    source_policy: str,
    model: str,
    prompt: str,
    num_predict: int,
    num_ctx: int,
    timeout_seconds: int,
    base_url: str,
    solver: bool = False,
    think: bool | None = None,
    show_passages: bool = False,
    session_dir: Path | None = None,
    ask: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Answer questions until /exit or end of input; returns the session summary.

    Setup problems (missing chunks or plot data, model not installed) raise
    before the first question; a backend error during a turn is printed and
    the chat goes on.
    """
    read_manifest(dataset_dir, "chunk")
    catalog = digitized_dir = data_sha = None
    if solver:
        catalog, digitized_dir, data_sha = digitized_catalog(dataset_dir)
        print(f"Solver: {len(catalog)} plot series from {digitized_dir}")
    check_model(model, base_url)
    chunks = read_jsonl(dataset_dir / "chunks.jsonl")
    print(f"Indexing {len(chunks)} chunks with {retriever}...", flush=True)
    index = build_index(retriever, chunks, embedding_model=embedding_model, device=device)
    session_dir = create_output_dir(session_dir or Path("outputs/chat") / uuid.uuid4().hex)

    options = {"temperature": 0.0, "top_p": 0.9, "num_predict": num_predict, "num_ctx": num_ctx}
    turns = 0
    print("Type a question, or /exit. Answers are not scientifically validated.")
    with open_jsonl(session_dir / "turns.jsonl") as write:
        while True:
            try:
                question = ask("KamiKnows> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question in EXIT_COMMANDS:
                break
            if not question:
                continue
            turns += 1
            passages, constraint = retrieve(index, chunks, question, top_k=top_k, source_policy=source_policy)
            context = {"question_id": f"chat_{turns:04d}", "question": question,
                       "source_constraint": constraint, "passages": passages}
            print(f"Sources requested: {', '.join(constraint['requested_arxiv_ids']) or 'none'}"
                  f" ({constraint['status']})")
            for p in passages:
                text = p["text"] if show_passages else p["text"][:240]
                print(f"[{p['label']}] {p['arxiv_id']} / {p['section_heading']} (score {p['score']:.3f})\n{text}")
            if catalog is not None:
                try:
                    check_plot_links(passages, digitized_dir, data_sha)
                except ValueError as exc:
                    print(f"Turn skipped: {exc}")
                    continue
            print("Generating...", flush=True)
            answer = answer_question(context, model=model, prompt=prompt, options=options, base_url=base_url,
                                     timeout_seconds=timeout_seconds, catalog=catalog, think=think)
            write({"created_at": utc_now(), **context, "answer": answer})
            if "solver" in answer:
                print_solver(answer)
            if answer["answer_status"] == "backend_error":
                print(f"Backend error: {answer['backend_error']}")
                continue
            print_answer(answer, passages)

    params = {"dataset_dir": str(dataset_dir), "retriever": retriever, "embedding_model": embedding_model,
              "device": device, "top_k": top_k, "source_policy": source_policy, "model": model,
              "prompt": prompt, "num_predict": num_predict, "num_ctx": num_ctx,
              "timeout_seconds": timeout_seconds, "base_url": base_url, "solver": solver, "think": think,
              "digitized_dir": str(digitized_dir) if digitized_dir else None}
    summary = {"turns": turns}
    write_manifest(session_dir, step="chat", params=params, inputs={"chunks": dataset_dir / "chunks.jsonl"},
                   summary=summary)
    print(f"Session saved to {session_dir}")
    return {**summary, "session_dir": str(session_dir)}
