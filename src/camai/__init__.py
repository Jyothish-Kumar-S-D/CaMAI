"""CaMAI - Career Management AI."""

__version__ = "0.1.0"


def main() -> None:
    """Run the API server: `uv run camai [--host H] [--port P] [--reload]`."""
    import argparse
    import logging

    import uvicorn

    parser = argparse.ArgumentParser(prog="camai", description=main.__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run(
        "camai.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
