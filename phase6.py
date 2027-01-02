import argparse
import json
from pathlib import Path

from phase6_collection import collect_history
from phase6_data import Panel, prepare
from phase6_experiment import ablate, evaluate, ratings, train
from phase6_sources import selection_audit
from utils import read_metadata, validate_season, write_metadata


def calendar(start, end, test, synthetic):
    years = [int(validate_season(s)[:4]) for s in (start, end, test)]
    first, last, holdout = years
    if first > last or not first <= holdout <= last or last > holdout + 1:
        raise ValueError("Provide ordered seasons with at most one post-test season.")
    if synthetic and (first < 2016 or last > 2024):
        raise ValueError("Fictional calendar supports 2016-17 through 2024-25.")
    return [f"{year}-{(year + 1) % 100:02d}" for year in range(first, last + 1)]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Court Index historical regular-season pipeline")
    parser.add_argument("command", choices=["collect", "update", "prepare", "audit", "train", "evaluate",
                                            "ablate", "ratings", "run"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--real", action="store_true", help="Require NBA data and real models")
    group.add_argument("--synthetic", action="store_true", help="Fictional development data only")
    parser.add_argument("--start-season", default="2016-17")
    parser.add_argument("--end-season")
    parser.add_argument("--test-season")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, help="JSON with alpha, grids, dynamic_grid or bootstrap")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/phase6"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase6"))
    parser.add_argument("--ratings-dir", type=Path, default=Path("outputs/ratings"))
    parser.add_argument("--collect", action="store_true", help="Collect missing real inputs before run")
    args = parser.parse_args(argv)
    try:
        command = args.command
        synthetic = args.synthetic
        if args.collect and (command != "run" or synthetic):
            raise ValueError("--collect requires run --real")
        if synthetic and command in ("collect", "update"):
            raise ValueError("Collection is only available in real mode")
        if args.seed < 0 or args.seed >= 2**32:
            raise ValueError("Expected an unsigned 32-bit seed")
        end = args.end_season or ("2022-23" if synthetic else "2026-27")
        test = args.test_season or min(end, "2025-26")
        seasons = calendar(args.start_season, end, test, synthetic)
        cfg = read_metadata(args.config) if args.config else {}
        if set(cfg) - {"alpha", "grids", "dynamic_grid", "bootstrap"}:
            raise ValueError("Unrecognized configuration keys")
        if command in ("run", "train", "evaluate", "ratings", "ablate") and seasons.index(test) < 6:
            raise ValueError("At least seven consecutive seasons through the test are required for calibrated priors")
        if args.collect or command in ("collect", "update"):
            collect_history(args.data_dir, seasons, update=command == "update")
            if command != "run":
                return 0
        if command in ("run", "prepare"):
            prepare(args.data_dir, seasons, test, synthetic=synthetic, seed=args.seed,
                    alpha=cfg.get("alpha"))
            if command == "prepare":
                return 0
        panel = Panel(args.data_dir, synthetic=synthetic, test=test, seasons=seasons, seed=args.seed)
        if command == "audit" and synthetic:
            raise ValueError("Archive selection audit requires real data")
        if command in ("run", "audit") and not synthetic:
            samples = {s: selection_audit(args.data_dir, s, panel.read(s, "possessions")) for s in seasons}
            write_metadata(args.reports_dir / panel.scope / "selection_bias.json",
                           {"manifest": panel.digest, "seasons": samples})
        paths = panel, args.models_dir, args.reports_dir
        if command in ("run", "train"):
            train(*paths, **{k: v for k, v in cfg.items() if k != "alpha"})
        if command in ("run", "evaluate"):
            result = evaluate(*paths)
            print(json.dumps({"test": test, "games": result["games"], "selected": result["selected"],
                              "metrics": result["pooled"][result["selected"]]}, indent=2))
        if command == "ablate":
            print(json.dumps(ablate(*paths), indent=2))
        if command in ("run", "ratings"):
            ratings(*paths, args.ratings_dir)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
