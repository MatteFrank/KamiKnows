"""Interactive chat: retrieval + grounded generation for questions typed in the terminal.

Each question is answered independently (previous turns are not in the prompt).
Every turn is saved in outputs/chat/<session>/turns.jsonl. With --solver, a
question whose passages include digitized plots is first planned and computed
on the plot data (as in generate.py --solver); the plan and numbers are shown.

Example:
    python scripts/chat.py --dataset-dir outputs/chunks_fastcalo_semantic_fd100_nobm \\
        --retriever dense --model qwen3:4b-instruct --base-url http://127.0.0.1:11434
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kamiknows.chat import run_chat
from kamiknows.embeddings import EMBEDDING_MODELS
from kamiknows.generation import PROMPTS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="output of chunk.py")
    parser.add_argument("--retriever", choices=["tfidf", "dense"], default="dense",
                        help="tfidf: lexical; dense: embeddings (default: dense)")
    parser.add_argument("--embedding-model", choices=sorted(EMBEDDING_MODELS), default="all-MiniLM-L6-v2",
                        help="used by --retriever dense (default: all-MiniLM-L6-v2)")
    parser.add_argument("--device", default="cpu", help="torch device for the encoder (default: cpu)")
    parser.add_argument("--top-k", type=int, default=5, help="passages per question (default: 5)")
    parser.add_argument("--source-policy", choices=["none", "explicit_arxiv"], default="explicit_arxiv",
                        help="explicit_arxiv: restrict to the arXiv ids written in the question (default)")
    parser.add_argument("--model", required=True, help="Ollama model tag, e.g. qwen3:4b-instruct")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="grounded",
                        help="grounded: strict abstention; synthesis: allows partial answers (default: grounded)")
    parser.add_argument("--num-predict", type=int, default=1024, help="maximum answer tokens (default: 1024)")
    parser.add_argument("--num-ctx", type=int, default=32768,
                        help="model context in tokens; fixed so prompts with plot tables are never truncated "
                             "by a server default (default: 32768)")
    parser.add_argument("--timeout-seconds", type=int, default=300, help="per answer (default: 300)")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434",
                        help="Ollama server (default: http://127.0.0.1:11434)")
    parser.add_argument("--solver", action="store_true",
                        help="plan and compute plot numbers with kamiknows.compute before answering "
                             "(needs chunks built with --digitized-dir)")
    parser.add_argument("--think", choices=["on", "off"],
                        help="ask a reasoning model to think before planning and answering (on) or not (off); "
                             "omitted, the model default applies")
    parser.add_argument("--show-passages", action="store_true", help="print full passage text")
    parser.add_argument("--session-dir", type=Path, help="default: outputs/chat/<random id>")
    args = parser.parse_args(argv)
    try:
        run_chat(dataset_dir=args.dataset_dir, retriever=args.retriever, embedding_model=args.embedding_model,
                 device=args.device, top_k=args.top_k, source_policy=args.source_policy, model=args.model,
                 prompt=args.prompt, num_predict=args.num_predict, num_ctx=args.num_ctx,
                 timeout_seconds=args.timeout_seconds, base_url=args.base_url, solver=args.solver,
                 think=None if args.think is None else args.think == "on",
                 show_passages=args.show_passages, session_dir=args.session_dir)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"chat failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
