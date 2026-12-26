"""python -m network_intelligence build | place | train | test | advantage | decide | spread | all | serve"""

import argparse
import logging

STEPS = ("build", "place", "train", "test", "advantage", "decide", "spread")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="network_intelligence", description="What time to promise, how far a delay travels, which hubs to repair."
    )
    parser.add_argument("job", choices=[*STEPS, "all", "serve"], help="one step, every step, or the web service")
    parser.add_argument("--workers", type=int, default=4, help="processes for the place step")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if args.job == "serve":
        import uvicorn

        uvicorn.run("network_intelligence.api:app", host=args.host, port=args.port)
        return
    from . import pipeline

    for step in STEPS if args.job == "all" else [args.job]:
        pipeline.run(step, args.workers)


if __name__ == "__main__":
    main()
