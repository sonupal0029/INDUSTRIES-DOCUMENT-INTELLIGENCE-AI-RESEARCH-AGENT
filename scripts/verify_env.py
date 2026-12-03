"""Verify the Phase 2 development environment."""

import importlib
import shutil
import sys

ok = True


def check(label: str, passed: bool, detail: str = "") -> None:
    global ok
    status = "OK" if passed else "FAIL"
    print(f"[{status}] {label} {detail}")


check(
    "Python 3.12",
    sys.version_info[:2] == (3, 12),
    f"(found {sys.version.split()[0]})",
)

check(
    "Virtual environment",
    sys.prefix != sys.base_prefix,
)

for module in ["pydantic", "dotenv", "numpy", "pandas", "pytest"]:
    try:
        imported = importlib.import_module(module)
        version = getattr(imported, "__version__", "")
        check(f"Import {module}", True, version)
    except ImportError:
        check(
            f"Import {module}",
            False,
            "- install backend/requirements.txt",
        )

check("Git on PATH", shutil.which("git") is not None)

print("\nEnvironment ready." if ok else "\nFix the FAIL lines and rerun.")
sys.exit(0 if ok else 1)
