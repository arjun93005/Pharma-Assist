"""Command line for Pharma Assist."""

import argparse
import asyncio
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from pharma_assist.config import StartupError, get_settings

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def main() -> None:
    parser = argparse.ArgumentParser(prog="pharma-assist", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="start the API and web page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    ask = commands.add_parser("ask", help="answer one question in the terminal")
    ask.add_argument("question")

    commands.add_parser("sync", help="create the database and index the documents")

    evaluate = commands.add_parser("eval", help="measure retrieval or answer quality")
    evaluate.add_argument("suite", choices=["retrieval", "answers"])
    evaluate.add_argument("--limit", type=int, help="run only the first N answer cases")

    commands.add_parser("worker", help="process queued extraction jobs (needs Redis)")

    export = commands.add_parser("export", help="write a sales summary to Excel")
    export.add_argument("--output", type=Path, default=Path("sales-summary.xlsx"))

    investigate = commands.add_parser("investigate", help="investigate a possible side effect")
    investigate.add_argument("question", help='for example "Can metformin cause lactic acidosis?"')

    benchmark = commands.add_parser("benchmark", help="score the investigator on known cases")
    benchmark.add_argument("--level", choices=["standard", "hard", "all"], default="all")
    benchmark.add_argument("--split", choices=["dev", "holdout", "all"], default="all")
    benchmark.add_argument("--with-label", action="store_true", help="let it read the drug label")
    benchmark.add_argument("--sample", type=int, default=0, help="use a new number to ask afresh")

    improve = commands.add_parser("improve", help="learn from mistakes and propose a new playbook")
    improve.add_argument("--rounds", type=int, default=3, choices=range(1, 11), metavar="1-10")

    playbook = commands.add_parser("playbook", help="list playbook versions or switch to one")
    playbook.add_argument("--use", type=int, metavar="VERSION")

    args = parser.parse_args()
    # Windows terminals may default to an encoding that cannot print every character.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    for noisy in ("httpx", "mcp", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.CRITICAL)

    try:
        _run(args)
    except StartupError as exc:
        sys.exit(f"Error: {exc}")


def _run(args: argparse.Namespace) -> None:
    match args.command:
        case "serve":
            import uvicorn

            from pharma_assist.api import create_app

            # Also keep the log in a file, so a problem can be looked into later.
            log_file = get_settings().state_dir / "app.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                log_file, maxBytes=1_000_000, backupCount=1, encoding="utf-8"
            )
            handler.setFormatter(logging.Formatter(LOG_FORMAT))
            logging.getLogger().addHandler(handler)

            uvicorn.run(create_app(), host=args.host, port=args.port, access_log=False)
        case "ask":
            asyncio.run(_ask(args.question))
        case "sync":
            _sync()
        case "investigate" | "benchmark" | "improve" | "playbook":
            _run_investigator(args)
        case "worker":
            from pharma_assist.jobs import run_worker

            asyncio.run(run_worker(get_settings()))
        case "export":
            from pharma_assist.excel import export_sales

            print(f"Saved {export_sales(get_settings(), args.output)}")
        case "eval":
            from pharma_assist import evaluation

            if args.suite == "retrieval":
                sys.exit(evaluation.run_retrieval(get_settings()))
            sys.exit(asyncio.run(evaluation.run_answers(get_settings(), args.limit)))


def _run_investigator(args: argparse.Namespace) -> None:
    from pharma_assist.investigator import commands

    settings = get_settings()
    match args.command:
        case "investigate":
            asyncio.run(commands.investigate(settings, args.question))
        case "benchmark":
            work = commands.benchmark(
                settings, args.level, args.split, args.with_label, args.sample
            )
            sys.exit(asyncio.run(work))
        case "improve":
            sys.exit(asyncio.run(commands.run_improvement(settings, args.rounds)))
        case "playbook":
            commands.playbook(settings, args.use)


async def _ask(question: str) -> None:
    from pharma_assist.assistant import Answer, open_assistant

    async with open_assistant(get_settings()) as assistant:
        async for item in assistant.stream(question):
            if not isinstance(item, Answer):
                print(f"  - {item}")
                continue
            print(f"\n{item.answer}\n")
            for source in item.sources:
                print(f"[{source.number}] {source.title} - {source.section}")


def _sync() -> None:
    from pharma_assist.assistant import build_index
    from pharma_assist.database import ensure_database
    from pharma_assist.rag.embeddings import create_embeddings

    settings = get_settings()
    ensure_database(settings.database_path)
    index, client = build_index(settings, create_embeddings(settings.embedding_model))
    print(f"Ready: {len(index.titles)} documents in {index.chunk_count} chunks.")
    client.close()


if __name__ == "__main__":
    main()
