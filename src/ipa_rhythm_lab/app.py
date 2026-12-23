"""Command-line entry point: ``python -m ipa_rhythm_lab.app``.

Commands:
- ``ui``: launch the local browser workbench (default host 127.0.0.1);
- ``render``: render rhythm text to a WAV file without the UI;
- ``analyze``: analyze a WAV file into annotation JSON/CSV;
- ``demo``: render the bundled allophony example.
"""

import argparse
import json
import sys
from pathlib import Path

from ipa_rhythm_lab import __version__, config
from ipa_rhythm_lab.audio.io import read_wav, write_wav
from ipa_rhythm_lab.pipeline import generate
from ipa_rhythm_lab.project.storage import (
    build_project_dict,
    export_annotations_csv,
    export_annotations_json,
    save_project,
)
from ipa_rhythm_lab.synthesis.base import VoiceSettings
from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend

DEMO_RHYTHM = """tempo: 100
meter: 4/4
sequence:
  - ipa: "tʰa"
    beat: 0
    duration_beats: 1
    label: "aspirated"
  - ipa: "ta"
    beat: 1
    duration_beats: 1
    label: "unaspirated"
  - ipa: "ɾa"
    beat: 2
    duration_beats: 1
    label: "tap"
  - ipa: "ʔa"
    beat: 3
    duration_beats: 1
    label: "glottalized"
"""


def _settings_from_args(args) -> VoiceSettings:
    return VoiceSettings(
        sample_rate=args.sample_rate,
        base_f0=args.f0,
        coarticulation=args.coarticulation,
        normalize=args.normalize,
    )


def _add_render_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("rhythm", help="Path to rhythm text file, or '-' for compact IPA argument")
    parser.add_argument("--ipa", default="", help="Compact IPA input used when rhythm is '-'")
    parser.add_argument("--out", required=True, help="Output WAV path")
    parser.add_argument("--f0", type=float, default=config.DEFAULT_BASE_F0)
    parser.add_argument("--sample-rate", type=int, default=config.DEFAULT_SAMPLE_RATE)
    parser.add_argument("--coarticulation", default="connected", choices=["connected", "syllable", "none"])
    parser.add_argument("--normalize", action="store_true", help="Normalize output peak (off by default)")
    parser.add_argument("--project-dir", default=None, help="Also save a full project directory here")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ipa-rhythm-lab", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ui_parser = subparsers.add_parser("ui", help="Launch the local browser workbench")
    ui_parser.add_argument("--port", type=int, default=8765)
    ui_parser.add_argument("--host", default="127.0.0.1")

    render_parser = subparsers.add_parser("render", help="Render rhythm text to WAV")
    _add_render_arguments(render_parser)

    analyze_parser = subparsers.add_parser("analyze", help="Analyze a WAV file into annotations")
    analyze_parser.add_argument("wav", help="Input WAV file")
    analyze_parser.add_argument("--out", required=True, help="Output annotations JSON path")
    analyze_parser.add_argument("--csv", default=None, help="Optional annotations CSV path")

    demo_parser = subparsers.add_parser("demo", help="Render the bundled allophony demo")
    demo_parser.add_argument("--out", default="allophony_demo.wav")
    demo_parser.add_argument("--project-dir", default=None)
    demo_parser.add_argument("--normalize", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "ui":
        from ipa_rhythm_lab.ui.server import run_server

        run_server(host=args.host, port=args.port)
        return 0

    if args.command == "render":
        rhythm_path = Path(args.rhythm)
        if args.rhythm == "-":
            ipa_text = args.ipa
            rhythm_text = ""
        else:
            rhythm_text = rhythm_path.read_text(encoding="utf-8")
            ipa_text = ""
        settings = _settings_from_args(args)
        outcome = generate(ipa_text, rhythm_text, settings)
        write_wav(args.out, outcome["result"].samples, settings.sample_rate)
        print(f"Wrote {args.out} ({outcome['result'].samples.size} samples at {settings.sample_rate} Hz)")
        for warning in outcome["result"].warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if args.project_dir:
            backend = outcome["backend"]
            document = build_project_dict(
                outcome["request"],
                outcome["spec"],
                settings,
                outcome["result"].warnings,
                backend.capabilities(),
                raw_ipa_text=ipa_text,
                raw_rhythm_text=rhythm_text,
            )
            save_project(
                args.project_dir,
                document,
                {"original": outcome["annotations"]},
                {"phrase": outcome["result"].samples},
                settings.sample_rate,
            )
            print(f"Saved project to {args.project_dir}")
        return 0

    if args.command == "analyze":
        audio, sample_rate = read_wav(args.wav)
        backend = KlattBaselineBackend()
        annotations = backend.analyze(audio, sample_rate)
        annotations.source = f"wav:{args.wav}"
        export_annotations_json(annotations, args.out)
        print(f"Wrote {args.out} ({annotations.n_frames} frames)")
        if args.csv:
            export_annotations_csv(annotations, args.csv)
            print(f"Wrote {args.csv}")
        return 0

    if args.command == "demo":
        settings = VoiceSettings(normalize=args.normalize)
        outcome = generate("", DEMO_RHYTHM, settings)
        write_wav(args.out, outcome["result"].samples, settings.sample_rate)
        print(f"Wrote {args.out}")
        for warning in outcome["result"].warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if args.project_dir:
            backend = outcome["backend"]
            document = build_project_dict(
                outcome["request"],
                outcome["spec"],
                settings,
                outcome["result"].warnings,
                backend.capabilities(),
                raw_rhythm_text=DEMO_RHYTHM,
            )
            save_project(
                args.project_dir,
                document,
                {"original": outcome["annotations"]},
                {"phrase": outcome["result"].samples},
                settings.sample_rate,
            )
            print(f"Saved project to {args.project_dir}")
        return 0

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
