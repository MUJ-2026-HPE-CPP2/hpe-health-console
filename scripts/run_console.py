"""Start the operator console.

On macOS, LightGBM needs libomp.dylib. If Homebrew or MacPorts has not
installed it, point the loader at the copy shipped with scikit-learn.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _sklearn_libomp_dir() -> Path | None:
    try:
        import sklearn
    except Exception:
        return None
    folder = Path(sklearn.__file__).resolve().parent / ".dylibs"
    if (folder / "libomp.dylib").is_file():
        return folder
    return None


def main() -> None:
    if sys.platform == "darwin" and os.environ.get("HPE_LIBOMP_READY") != "1":
        folder = _sklearn_libomp_dir()
        if folder is not None:
            current = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = (
                str(folder) if not current else str(folder) + os.pathsep + current
            )
        os.environ["HPE_LIBOMP_READY"] = "1"
        os.execv(
            sys.executable,
            [sys.executable, "-m", "src.dashboards.web_api.app", *sys.argv[1:]],
        )
    from src.dashboards.web_api.app import main as serve

    serve()


if __name__ == "__main__":
    main()
