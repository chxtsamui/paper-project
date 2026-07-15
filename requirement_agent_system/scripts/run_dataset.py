"""Run a dataset with the full RequirementDrivenPipeline."""

from __future__ import annotations

from pathlib import Path

from experiment_utils import dataset_arg_parser, load_dataset_items, run_items, save_json
from config import PipelineConfig
from pipeline import RequirementDrivenPipeline


def main() -> None:
    parser = dataset_arg_parser("Run dataset with the full pipeline.")
    parser.add_argument("--max-plans", type=int, default=3)
    parser.add_argument("--max-repair-attempts", type=int, default=2)
    parser.add_argument("--memory", default="data/failure_memory.json")
    parser.add_argument("--reset-memory", action="store_true", help="Clear failure memory before running.")
    parser.add_argument("--use-error-analyzer-v2", action="store_true", default=False)
    parser.add_argument("--use-error-routing", action="store_true", default=False)
    parser.add_argument("--use-failure-memory", action="store_true", default=False)
    parser.add_argument("--allow-test-regeneration", action="store_true", default=False)
    parser.add_argument("--benchmark-mode", action="store_true", default=True)
    parser.add_argument("--no-benchmark-mode", dest="benchmark_mode", action="store_false")
    parser.add_argument("--memory-scope", choices=["none", "per_sample", "global"], default="none")
    args = parser.parse_args()

    items = load_dataset_items(args.dataset, args.max_items)
    if args.reset_memory:
        memory_path = Path(args.memory)
        if not memory_path.is_absolute():
            memory_path = Path(__file__).resolve().parents[1] / memory_path
        save_json(memory_path, [])
        print(f"[Ours] reset failure memory: {memory_path}")

    config = PipelineConfig(
        benchmark_mode=args.benchmark_mode,
        use_error_analyzer_v2=args.use_error_analyzer_v2,
        use_error_routing=args.use_error_routing,
        use_failure_memory=args.use_failure_memory,
        allow_test_regeneration=args.allow_test_regeneration,
        memory_scope=args.memory_scope,
    )

    pipeline = RequirementDrivenPipeline(
        max_plans=args.max_plans,
        max_repair_attempts=args.max_repair_attempts,
        memory_path=args.memory,
        config=config,
    )

    project_root = Path(__file__).resolve().parents[1]

    def run_one(sample: dict) -> dict:
        repo_path = sample.get("repo_path")
        resolved_repo_path = None
        if repo_path:
            path = Path(str(repo_path))
            resolved_repo_path = str(path if path.is_absolute() else project_root / path)
        return pipeline.run(str(sample.get("requirement", "")), repo_path=resolved_repo_path)

    results = run_items(
        items,
        Path(args.output),
        "Ours",
        run_one,
        result_metadata={"system_version": config.system_version(), "config": config.to_dict()},
    )
    succeeded = sum(1 for item in results if item.get("success"))
    print(f"[Ours] finished: {succeeded}/{len(results)} succeeded -> {args.output}")


if __name__ == "__main__":
    main()
