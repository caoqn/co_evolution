from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from co_evolution.experiments.alfworld import AlfworldExperimentRunner, AlfworldMemoryLoader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--data-path", default="data/alfworld/generated_memories.json")
    parser.add_argument("--bank-dir", default="runs/alfworld/banks")
    parser.add_argument("--output-dir", default="runs/alfworld")
    parser.add_argument("--model", default="mock")
    parser.add_argument("--real-llm", action="store_true")
    parser.add_argument("--llm-provider", default="config", choices=["config", "qwen", "deepseek", "openai_compatible"])
    args = parser.parse_args()

    loader = AlfworldMemoryLoader(args.data_path)
    runner = AlfworldExperimentRunner(
        bank_dir=args.bank_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        real_llm=args.real_llm,
        llm_provider=args.llm_provider,
    )
    summary = runner.train(loader.load_train(), limit=args.limit)
    print(summary)


if __name__ == "__main__":
    main()
