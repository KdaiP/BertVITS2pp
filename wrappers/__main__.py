"""Command-line interface to the public wrappers."""

import argparse
import json
import os
from pathlib import Path

from . import (
    BertVITS2ppInference,
    BertVITS2ppLabeler,
    BertVITS2ppPreprocessor,
    BertVITS2ppTrainer,
    TrainConfig,
)
from ._internal.io import BASE_CHECKPOINT, LANGUAGES


def main():
    parser = argparse.ArgumentParser(prog="python -m wrappers", description="BertVITS2pp speech tools")
    sub = parser.add_subparsers(dest="command", required=True)

    label = sub.add_parser("label", help="Slice and transcribe audio files or directories")
    label.add_argument("audio_sources", nargs="+")
    label.add_argument("--speaker-id", type=int, nargs="+", default=[0])
    label.add_argument("--output-audio-dir", required=True)
    label.add_argument("--output-filelist-path", required=True)
    label.add_argument("--asr-model-path")
    label.add_argument("--compile-asr", action="store_true", help="Compile CUDA decoding for repeated full ASR batches")
    label.add_argument("--max-duration", type=float, default=20.0)
    label.add_argument("--slice-short-audio", action=argparse.BooleanOptionalAction, default=True)

    prep = sub.add_parser("preprocess", help="Extract compact BERT features and a training manifest")
    prep.add_argument("input_filelist_path")
    prep.add_argument("--output-bert-dir", required=True)
    prep.add_argument("--output-filelist-path", required=True)
    prep.add_argument("--min-duration", type=float, default=argparse.SUPPRESS,
                      help="Minimum clip duration in seconds (inclusive)")
    prep.add_argument("--max-duration", type=float, default=argparse.SUPPRESS,
                      help="Maximum clip duration in seconds (inclusive)")
    for command, size in ((label, 8), (prep, 32)):
        command.add_argument("--batch-size", type=int, default=size, help="Batch size per device")
        command.add_argument("--prefetch-workers", type=int, default=2)
        group = command.add_mutually_exclusive_group()
        group.add_argument("--device", default="auto")
        group.add_argument("--devices", nargs="+", type=int, metavar="ID", help="Visible CUDA indices, e.g. 0 1")

    train = sub.add_parser("train", help="Train or resume using a TrainConfig JSON file")
    train.add_argument("--config", required=True)
    for command in (label, prep, train):
        command.add_argument("--events-file", type=Path, help="Append live JSONL progress events to this file")
    export = sub.add_parser("export", help="Export generator weights and synthesis configuration")
    export.add_argument("checkpoint_path")
    export.add_argument("output_path")
    export.add_argument("--speaker-map", dest="speaker_map_path", metavar="JSON",
                        help="Add or replace speaker names by ID")
    infer = sub.add_parser("infer", help="Synthesize speech")
    infer.add_argument("text")
    infer.add_argument("--output-path", required=True)
    infer.add_argument("--reference-audio", nargs="+", metavar="FILE",
                       help="Use one or more audio clips as the voice")
    infer.add_argument("--reference-weights", nargs="+", type=float, metavar="WEIGHT",
                       help="Relative weight per reference clip, in input order (default: equal weights)")
    infer.add_argument("--noise-scale", type=float, default=argparse.SUPPRESS)
    infer.add_argument("--sentence-pause", type=float, default=argparse.SUPPRESS, metavar="SECONDS",
                       help="Silence added between chunks split at a sentence boundary (default 0.2 s)")
    infer.add_argument("--clause-pause", type=float, default=argparse.SUPPRESS, metavar="SECONDS",
                       help="Silence added between chunks split at a clause boundary (default 0.1 s)")
    serve = sub.add_parser("serve", help="Serve the OpenAI-compatible speech API")
    serve.add_argument("--host", default=argparse.SUPPRESS, help="Bind address (default 127.0.0.1)")
    serve.add_argument("--port", type=int, default=argparse.SUPPRESS, help="Listening port (default 8000)")
    serve.add_argument("--served-model-name", default=argparse.SUPPRESS,
                       help="Model ID exposed to clients (default tts-1)")
    for command in (infer, serve):
        command.add_argument("--checkpoint-path", default=BASE_CHECKPOINT)
        command.add_argument("--speaker", "--speaker-id", dest="speaker_id", default=0, help="Speaker ID or name")
        command.add_argument("--language", choices=(*LANGUAGES, "auto"), default=argparse.SUPPRESS)
        command.add_argument("--exclude-languages", nargs="+", metavar="LANG", default=argparse.SUPPRESS,
                             help="Languages to exclude from auto detection, e.g. ja ko")
        command.add_argument("--device", default="auto")
    for command in (prep, infer, serve):
        command.add_argument("--bert-model-path")
        command.add_argument("--dictionary-path")
    webui = sub.add_parser("webui", help="Launch the BertVITS2pp Studio web interface")
    webui.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    webui.add_argument("--port", type=int, default=7860)
    webui.add_argument("--workspace", default="workspace", help="Workspace directory (default ./workspace)")
    webui.add_argument("--token", help="Access token; generated automatically for non-loopback hosts")
    webui.add_argument("--bert-model-path")

    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "webui":
        from webui.server import main as webui_main

        webui_main(**args)
        return
    path = args.pop("events_file", None)
    if path is None or (command == "train" and int(os.getenv("RANK", 0)) != 0):
        _run(command, args)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        def write(event):
            stream.write(json.dumps({"task": command, **event}, ensure_ascii=False, allow_nan=False) + "\n")

        write(dict(event="start"))
        try:
            result = _run(command, args, on_event=write)
        except Exception as exc:
            write(dict(event="error", message=str(exc)))
            raise
        write(dict(event="done", **result))


def _run(command, args, on_event=None):
    if command == "label":
        labeler = BertVITS2ppLabeler(
            args.pop("asr_model_path"), device=args.pop("device"), devices=args.pop("devices")
        )
        if len(args["speaker_id"]) == 1:
            args["speaker_id"] = args["speaker_id"][0]
        count = labeler.label(**args, on_event=on_event)
        return dict(rows=count, filelist_path=args["output_filelist_path"])
    if command == "train":
        config = json.loads(Path(args["config"]).read_text(encoding="utf-8"))
        checkpoint = BertVITS2ppTrainer(TrainConfig(**config)).train(on_event=on_event)
        return dict(checkpoint_path=str(checkpoint))
    if command == "export":
        return BertVITS2ppTrainer.export(**args)

    frontend = {k: args.pop(k) for k in ("bert_model_path", "device", "dictionary_path")}
    if command == "preprocess":
        processor = BertVITS2ppPreprocessor(**frontend, devices=args.pop("devices"))
        stats = processor.preprocess(**args, on_event=on_event)
        return dict(stats=stats, filelist_path=args["output_filelist_path"])

    inference = BertVITS2ppInference(args.pop("checkpoint_path"), **frontend)
    if command == "serve":
        inference.serve(**args)
    else:
        inference.synthesize(**args)


if __name__ == "__main__":
    main()
