"""Perplexity of a Hugging Face causal language model on the papers of parse runs.

Example (one GPU):
    sbatch --job-name=KK-ppl scripts/finetune/run_gpu.slurm scripts/finetune/perplexity.py \\
        --parsed-dir outputs/parsed_higgs30 outputs/parsed_fastcalo23 \\
        --model <path of the model> \\
        --output-dir outputs/perplexity_higgs30_fastcalo23_qwen3-4b-base
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kamiknows.finetune.perplexity import run_perplexity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parsed-dir", type=Path, nargs="+", required=True, help="parse runs to score")
    parser.add_argument("--model", required=True, help="Hugging Face model directory or id (local files)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=2048, help="tokens per window (default: 2048)")
    parser.add_argument("--stride", type=int, default=1024, help="tokens a window advances (default: 1024)")
    parser.add_argument("--device", default="cuda", help="default: cuda")
    args = parser.parse_args(argv)
    try:
        summary = run_perplexity(parsed_dirs=args.parsed_dir, model_path=args.model, output_dir=args.output_dir,
                                 max_length=args.max_length, stride=args.stride, device=args.device)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"perplexity failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
