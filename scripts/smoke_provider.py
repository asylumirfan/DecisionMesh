import argparse
import json
from time import perf_counter

from decisionmesh.models.llm import ModelProviderError, build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one explicitly opted-in model request.")
    parser.add_argument("--tier", choices=("cheap", "strong"), required=True)
    parser.add_argument("--allow-live", action="store_true", help="Allow one billable request.")
    args = parser.parse_args()
    if not args.allow_live:
        parser.error("--allow-live is required.")
    try:
        model = build_model(args.tier)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        if model.provider not in ("openai", "anthropic"):
            parser.error("Configure a real provider for the selected tier.")
        started = perf_counter()
        try:
            response = model.generate_with_usage("Reply with the word ready.")
        except ModelProviderError as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps({
            "success": True,
            "provider": response.provider,
            "model": response.model,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "usage_estimated_cost": response.usage_estimated_cost,
            "actual_cost": response.actual_cost,
            "latency_ms": (perf_counter() - started) * 1000,
        }))
    finally:
        model.close()


if __name__ == "__main__":
    main()
