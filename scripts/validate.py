"""Score KamiKnows answers with the no-LLM methods named in the answer key (scoring_method_no_llm).

What each question type gets (column scoring_method_no_llm of the CSV):
  multiple_choice   accuracy + evidence_section_f1
  short_answer      normalized_em + token_f1 + keypoint_coverage + evidence_section_f1
  open_ended        token_f1 + rougeL + keypoint_coverage + evidence_section_f1
  information absent  answerability_accuracy (did the model say the paper does not contain it)

How each score is computed here:
  accuracy           letter extracted from the answer == gold option (abstain / no letter = 0)
  normalized_em      answer == gold after lowercasing, dropping punctuation, articles, spaces
  token_f1           word overlap F1 between answer and gold answer (SQuAD style)
  rougeL             F1 of the longest common word subsequence
  keypoint_coverage  share of key points found in the answer. No LLM: a key point counts as
                     found if at least KP_THRESHOLD of its content words (instruction verbs
                     like "identify", "explain" and stop words removed) appear in the answer.
                     It is a rough word check, not a judgement of meaning.
  evidence_section_f1  sections of the chunks the answer cites vs gold_evidence_sections.
                     A cited chunk matches a gold section if its own section or a section
                     containing it has that title (fuzzy match; the gold names top-level
                     sections, chunks carry the subsection) and it comes from the gold paper.
                     A letter with all text in Front matter / Main text matches any gold
                     section of that paper.
  answerability_accuracy  answer_status == insufficient_evidence
On answerable questions an abstention scores 0 everywhere.
numeric_targets_json is empty in both answer keys, so no numeric tolerance score is computed.

usage (from the KamiKnows repo root):
  python scripts/validate.py --questions data/questions/higgs_papers.jsonl \
      --parsed-dir outputs/parsed_higgs30 [--out-dir DIR] RUN_DIR [RUN_DIR ...]
Writes per_question.tsv and summary.json for each run into --out-dir/<run name>/ if given.
"""
import argparse
import collections
import json
import re
import string
from pathlib import Path

KP_THRESHOLD = 0.6
STOP = set("""a an the of in on at to for from by with and or as is are was were be been being this that these those
it its their there which what how why when where who whom than then into onto over under between within without
not no do does did can could should would may might must will shall also such both each any all other others more
most less very same so if but about across per via using use used uses""".split())
INSTRUCTION = set("""identify tell explain describe mention state distinguish note give report specify indicate list
name show say clarify define recognize recognise point out compare discuss summarize summarise""".split())
BACK = {"front matter", "references", "acknowledgments", "acknowledgements", "the cms collaboration",
        "the atlas collaboration", "main text", "full text"}
ROMAN = r"(?:[ivxlc]+|[a-z]|\d+(?:\.\d+)*)"


# ---------- text scores ----------
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def toks(s):
    return normalize(re.sub(r"\[C\d+\]", " ", s)).split()


def token_f1(pred, gold):
    p, g = toks(pred), toks(gold)
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g or not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def rouge_l(pred, gold):
    p, g = toks(pred), toks(gold)
    if not p or not g:
        return 0.0
    prev = [0] * (len(g) + 1)
    for x in p:
        cur = [0]
        for j, y in enumerate(g):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    pr, rc = lcs / len(p), lcs / len(g)
    return 2 * pr * rc / (pr + rc)


def stem(w):
    for suf in ("ing", "es", "s", "ed"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def keypoint_coverage(pred, points):
    """Return (share of key points found, list of 0/1 per point)."""
    have = {stem(w) for w in toks(pred)}
    found = []
    for kp in points:
        words = [stem(w) for w in toks(kp) if w not in STOP and w not in INSTRUCTION]
        found.append(int(bool(words) and sum(w in have for w in words) / len(words) >= KP_THRESHOLD))
    return (sum(found) / len(found) if found else None), found


def letter(ans, options):
    ans = re.sub(r"\[C\d+\]", " ", ans)
    labels = [o["label"] for o in options]
    m = re.search(r"\b(?:option|answer(?: is)?)\s*[:(]?\s*([A-D])\b", ans, re.I) or re.match(r"\s*\(?([A-D])[).:\s]", ans + " ")
    if m and m.group(1).upper() in labels:
        return m.group(1).upper()
    found = {l for l in labels if re.search(rf"(?<![A-Za-z]){l}\)", ans)}
    if len(found) == 1:
        return found.pop()
    texts = [o["label"] for o in options if o["text"].lower() in ans.lower()]
    if len(texts) == 1:
        return texts[0]
    if set(labels) == {"A", "B"} and options[0]["text"] == "True":
        t, f = re.search(r"\btrue\b", ans, re.I), re.search(r"\bfalse\b", ans, re.I)
        if t and not f:
            return "A"
        if f and not t:
            return "B"
    return None


# ---------- evidence sections ----------
def norm_head(s):
    s = re.sub(r"\$[^$]*\$", " ", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def gold_parts(g):
    out = []
    for part in re.split(r"[;,]", g):
        part = re.sub(r"\b(eqs?|figs?|tables?|table|sec|section|appendix)\b.*$", "", part.strip(), flags=re.I)
        part = re.sub(rf"^\s*(?:{ROMAN}\.?\s+)+", "", part.strip(), flags=re.I)
        part = re.sub(r"^(unnumbered )?main text:?\s*", "MAIN ", part, flags=re.I)
        n = norm_head(part)
        if n:
            out.append(n)
    return out


def section_match(gold, heading, is_letter):
    h = norm_head(heading)
    if is_letter:
        return h in ("front matter", "main text", "full text")
    for p in gold_parts(gold):
        if p.startswith("main") or p == "abstract":
            if h in ("front matter", "full text", "main text"):
                return True
            continue
        if h and (p == h or (len(h) > 4 and h in p) or (len(p) > 4 and p in h)):
            return True
    return False


def section_f1(cited, gold, is_letter):
    """cited: one list of headings per cited chunk (its section and the sections containing it),
    empty for a chunk from another paper; gold: gold section strings."""
    cited = list(dict.fromkeys(tuple(c) for c in cited))
    gold = list(dict.fromkeys(gold))
    if not gold:
        return None
    if not cited:
        return 0.0
    hit = lambda g, path: any(section_match(g, h, is_letter) for h in path)
    pr = sum(any(hit(g, path) for g in gold) for path in cited) / len(cited)
    rc = sum(any(hit(g, path) for path in cited) for g in gold) / len(gold)
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def section_paths(chunks_path, parsed_dir):
    """chunk_id -> [own heading, parent heading, ...] from the parsed sections' levels."""
    paths = {}
    for line in open(Path(parsed_dir) / "papers.jsonl"):
        pid = json.loads(line)["paper_id"]
        stack = []
        for sec in json.load(open(Path(parsed_dir) / "papers" / pid / "sections.json")):
            level = sec.get("level") or 1
            stack = [x for x in stack if x[0] < level] + [(level, sec["heading"])]
            paths[pid, sec["section_id"]] = [h for _, h in reversed(stack)]
    out = {}
    for line in open(chunks_path):
        c = json.loads(line)
        out[c["chunk_id"]] = paths.get((c["paper_id"], c.get("section_id")), [c["section_heading"]])
    return out


def letters_in(parsed_dir):
    out = set()
    for line in open(Path(parsed_dir) / "papers.jsonl"):
        paper = json.loads(line)
        heads = {norm_head(x["heading"]) for x in json.load(open(Path(parsed_dir) / "papers" / paper["paper_id"] / "sections.json"))}
        if not heads - BACK:
            out.add(paper["arxiv_id"])
    return out


# ---------- main ----------
def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def score_run(run, qs, letters, parsed_dir):
    answers = {json.loads(l)["question_id"]: json.loads(l) for l in open(run / "answers.jsonl")}
    retrieval = Path(json.load(open(run / "manifest.json"))["params"]["retrieval_dir"])
    dataset = Path(json.load(open(retrieval / "manifest.json"))["params"]["dataset_dir"])
    paths = section_paths(dataset / "chunks.jsonl", parsed_dir)
    heads = {}
    for l in open(retrieval / "contexts.jsonl"):
        c = json.loads(l)
        heads[c["question_id"]] = {p["chunk_id"]: p["arxiv_id"] for p in c["passages"]}
    rows = []
    for qid, q in qs.items():
        a = answers[qid]
        st, text = a.get("answer_status"), a.get("answer") or ""
        answered = st == "answered"
        kind = "information_absent" if q["expected_behavior"] == "insufficient_evidence" else q["question_type"]
        r = {"question_id": qid, "type": kind, "variant": q.get("source_variant", "explicit"), "status": st,
             "accuracy": None, "letter": None, "normalized_em": None, "token_f1": None, "rougeL": None,
             "keypoint_coverage": None, "keypoints_found": "", "evidence_section_f1": None,
             "answerability_accuracy": None}
        if kind == "information_absent":
            r["answerability_accuracy"] = int(st == "insufficient_evidence")
            rows.append(r)
            continue
        golds = [q["gold_option"]] if kind == "multiple_choice" else [q["reference_answer"]] + [g for g in q.get("reference_answers", []) if isinstance(g, str)]
        if kind == "multiple_choice":
            r["letter"] = letter(text, q["options"]) if answered else None
            r["accuracy"] = int(r["letter"] == q["gold_option"])
        else:
            r["token_f1"] = max(token_f1(text, g) for g in golds) if answered else 0.0
            if kind == "short_answer":
                r["normalized_em"] = int(answered and any(normalize(text) == normalize(g) for g in golds))
            else:
                r["rougeL"] = max(rouge_l(text, g) for g in golds) if answered else 0.0
            cov, found = keypoint_coverage(text if answered else "", q.get("required_answer_points", []))
            r["keypoint_coverage"], r["keypoints_found"] = cov, "".join(map(str, found))
        cited = [paths[cid] if heads[qid].get(cid) in q["expected_arxiv_ids"] else []
                 for cid in (a.get("citation_validation") or {}).get("cited_chunk_ids", [])] if answered else []
        r["evidence_section_f1"] = section_f1(cited, q.get("gold_evidence_sections", []), q["expected_arxiv_ids"][0] in letters)
        rows.append(r)
    return rows


def summarize(rows):
    out = {}
    for group in ("type", "variant"):
        for key in sorted({r[group] for r in rows}):
            sel = [r for r in rows if r[group] == key]
            s = {"n": len(sel), "abstained": sum(r["status"] != "answered" for r in sel)}
            for m in ("accuracy", "answerability_accuracy", "normalized_em", "token_f1", "rougeL", "keypoint_coverage", "evidence_section_f1"):
                v = mean(r[m] for r in sel)
                if v is not None:
                    s[m] = v
            out[f"{group}={key}"] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--parsed-dir", required=True, help="parsed corpus dir: section levels and letters (all text in Front matter)")
    ap.add_argument("--out-dir")
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    qs = {json.loads(l)["question_id"]: json.loads(l) for l in open(args.questions)}
    letters = letters_in(args.parsed_dir)
    summaries = {}
    for run in map(Path, args.runs):
        rows = score_run(run, qs, letters, args.parsed_dir)
        summaries[run.name] = summarize(rows)
        if args.out_dir:
            d = Path(args.out_dir) / run.name
            d.mkdir(parents=True, exist_ok=True)
            cols = list(rows[0])
            with open(d / "per_question.tsv", "w") as f:
                f.write("\t".join(cols) + "\n")
                for r in rows:
                    f.write("\t".join("" if r[c] is None else f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
            json.dump({"run": str(run), "questions": args.questions, "kp_threshold": KP_THRESHOLD,
                       "summary": summaries[run.name]}, open(d / "summary.json", "w"), indent=2)
    metrics = ("n", "abstained", "accuracy", "answerability_accuracy", "normalized_em", "token_f1", "rougeL", "keypoint_coverage", "evidence_section_f1")
    for name, s in summaries.items():
        print(f"\n== {name}")
        print(f"{'':28s}" + "".join(f"{m[:12]:>13s}" for m in metrics))
        for key, v in s.items():
            print(f"{key:28s}" + "".join(f"{('' if v.get(m) is None else v[m]):>13}" for m in metrics))


if __name__ == "__main__":
    main()
