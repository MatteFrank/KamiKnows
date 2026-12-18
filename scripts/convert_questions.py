"""Convert a questions CSV + answer key CSV (Higgs / new FastCalo format) into a KamiKnows questions JSONL.

Used for data/questions/higgs_papers.jsonl (with --add-arxiv-prefix) and
fastcalo18_simulation.jsonl. Notes:
  - the CSV separator (';' or ',') is detected from the header;
  - the answer key column may be reference_answers_json or reference_answer_json;
  - "Using arXiv:<id>, " is added only with --add-arxiv-prefix and only to questions
    that do not already name a paper; questions without arXiv stay implicit
    (explicit_arxiv retrieval then searches the whole corpus);
  - source_variant: explicit if the final question names arXiv, else implicit.

usage: python scripts/convert_questions.py QUESTIONS_CSV ANSWERS_CSV OUT_JSONL [--add-arxiv-prefix]
"""
import ast
import csv
import json
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
add_prefix = "--add-arxiv-prefix" in sys.argv
questions_csv, answers_csv, out_path = map(Path, args)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        return list(csv.DictReader(f, delimiter=";" if header.count(";") > header.count(",") else ","))


def loads(text, default):
    """JSON, or a Python literal list (the new FastCalo CSV writes options and key points that way)."""
    if not text or not text.strip():
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


questions = read(questions_csv)
answers = {row["question_id"]: row for row in read(answers_csv)}
assert len(answers) == len(questions) == len({q["question_id"] for q in questions})

records = []
for q in questions:
    a = answers[q["question_id"]]
    assert a["arxiv_id"] == q["arxiv_id"] and a["paper_version"] == q["paper_version"]
    arxiv_id = q["arxiv_id"] + q["paper_version"]
    question = q["question"].strip()
    if add_prefix and "arXiv" not in question:
        question = f"Using arXiv:{arxiv_id}, {question[0].lower() + question[1:] if not question[:2].isupper() else question}"
    options = loads(q["options"], [])
    reference = a["gold_answer"].strip()
    if options:
        question += " Options: " + "; ".join(f"{o['label']}) {o['text']}" for o in options) + "."
        question += " Give the letter of the correct option."
        chosen = {o["label"]: o["text"] for o in options}
        reference = f"{reference}: {chosen[reference]}" if reference in chosen else reference
    answerable = q["answerable_from_paper"].strip() == "True"
    evidence = [
        {"arxiv_id": arxiv_id, "section_heading": e.get("section", ""), "detail": e.get("detail", "")}
        for e in loads(a["evidence"], [])
    ]
    records.append({
        "question_id": q["question_id"],
        "question": question,
        "source_variant": "explicit" if "arXiv:" in question else "implicit",
        "expected_behavior": "answerable" if answerable else "insufficient_evidence",
        "expected_arxiv_ids": [arxiv_id],
        "required_all_expected_sources": False,
        "reference_answer": reference,
        "required_answer_points": loads(a["key_points"], []),
        "reference_evidence": evidence,
        "question_type": q["question_type"],
        "category": q["category"],
        "difficulty": q["difficulty"],
        "options": options,
        "gold_option": a["gold_answer"].strip() if options else None,
        "reference_answers": loads(a.get("reference_answers_json") or a.get("reference_answer_json"), []),
        "numeric_targets": loads(a["numeric_targets_json"], []),
        "gold_evidence_sections": loads(a["gold_evidence_sections_json"], []),
        "evaluation_method": a["evaluation_method"],
        "scoring_method_no_llm": a["scoring_method_no_llm"],
        "paper_title": q["paper_title"],
    })

with open(out_path, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(records)} questions to {out_path}")
