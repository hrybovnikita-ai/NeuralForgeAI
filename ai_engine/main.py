"""Start the API when invoked with ``python main.py`` from ai_engine."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "backend" / "main.py"),
        run_name="__main__",
    )
