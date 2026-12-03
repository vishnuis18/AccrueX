"""Allow invoking the CLI via `python -m bond_engine`."""

from bond_engine.main import main

if __name__ == "__main__":
    raise SystemExit(main())
