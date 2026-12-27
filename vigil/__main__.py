"""Command line entry point for batch analysis and event filtering."""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from vigil.config import load_config
from vigil.domain.models import EventType
from vigil.gateways.video import EXTENSIONS
from vigil.report import Report


def _write_report(path: Path, report: Report) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".vigil-",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as handle:
        temp = Path(handle.name)
        try:
            handle.write(report.model_dump_json())
            handle.write("\n")
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _analyze(args: argparse.Namespace) -> int:
    from vigil.services.analysis import Analyzer

    source = args.input
    if source.is_dir():
        inputs = sorted(
            path
            for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in EXTENSIONS
        )
    elif source.is_file():
        inputs = [source]
    else:
        raise ValueError(f"input does not exist: {source}")
    if not inputs:
        raise ValueError(f"no supported videos in {source}")

    config = load_config(args.analysis_config or args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    basenames = Counter(path.stem for path in inputs)
    include_extensions = any(count > 1 for count in basenames.values())
    analyzer = Analyzer(config)
    failures = 0
    for index, path in enumerate(inputs, 1):
        output_name = path.name if include_extensions else path.stem
        destination = args.output / f"{output_name}.json"
        print(f"[{index}/{len(inputs)}] {path.name}", file=sys.stderr, flush=True)
        try:
            report = analyzer.analyze(path)
            _write_report(destination, report)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"{path.name}: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(destination, flush=True)
    return 1 if failures else 0


def _filter(args: argparse.Namespace) -> int:
    report = Report.model_validate_json(args.report.read_text(encoding="utf-8"))
    events = report.filter_events(
        event_type=args.type,
        label=args.label,
        zone=args.zone,
        track_id=args.track_id,
        start=args.start,
        end=args.end,
    )
    if args.keyword:
        keyword = args.keyword.casefold()
        events = [
            event
            for event in events
            if keyword in event.description.casefold()
            or keyword in (event.caption or "").casefold()
        ]
    print(json.dumps([event.model_dump(mode="json") for event in events], indent=2))
    return 0


def _models(args: argparse.Namespace) -> int:
    directory = load_config(args.config).models.dir
    for path in sorted(directory.iterdir()):
        if path.suffix == ".pt" or path.name.endswith("_openvino_model"):
            print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vigil", description="Batch video event analysis")
    parser.add_argument("-c", "--config", type=Path, help="YAML analysis configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="analyze one video or a directory")
    analyze.add_argument("input", type=Path)
    analyze.add_argument("-o", "--output", type=Path, required=True)
    analyze.add_argument("-c", "--config", type=Path, dest="analysis_config")
    analyze.add_argument(
        "--no-vlm", action="store_true", help="use deterministic descriptions and summary"
    )
    analyze.set_defaults(run=_analyze)

    query = commands.add_parser("filter", help="query events in a JSON report")
    query.add_argument("report", type=Path)
    query.add_argument("--type", type=EventType, choices=list(EventType))
    query.add_argument("--label")
    query.add_argument("--zone")
    query.add_argument("--track-id", type=int)
    query.add_argument("--start", type=float)
    query.add_argument("--end", type=float)
    query.add_argument("--keyword")
    query.set_defaults(run=_filter)

    models = commands.add_parser("models", help="list available local model artifacts")
    models.set_defaults(run=_models)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"vigil: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
