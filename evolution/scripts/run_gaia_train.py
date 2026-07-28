from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from co_evolution.experiments.gaia import GaiaDatasetLoader, GaiaExperimentRunner


def parse_levels(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", default="1,2,3")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--data-root", default="data/gaia")
    parser.add_argument("--agent-pool-root", default="data/agents/gaia")
    parser.add_argument("--bank-dir", default="runs/gaia/banks")
    parser.add_argument("--output-dir", default="runs/gaia")
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--real-llm", action="store_true")
    parser.add_argument("--llm-provider", default="config", choices=["config", "qwen", "deepseek", "openai_compatible"])
    args = parser.parse_args()

    loader = GaiaDatasetLoader(args.data_root)
    runner = GaiaExperimentRunner(
        bank_dir=args.bank_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        real_llm=args.real_llm,
        llm_provider=args.llm_provider,
        agent_pool_root=args.agent_pool_root,
    )
    summary = runner.train(loader.load_train(parse_levels(args.levels)), limit=args.limit)
    print(summary)


if __name__ == "__main__":
    main()
