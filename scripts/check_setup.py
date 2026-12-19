"""
Environment check. Run this before the first `streamlit run app.py`:

    python scripts/check_setup.py

It never raises: it prints a report and exits with 0 when everything needed is
present, 1 when something has to be fixed.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_PACKAGES = [
    ("langchain", "langchain"),
    ("langchain_core", "langchain-core"),
    ("langchain_ollama", "langchain-ollama"),
    ("langchain_chroma", "langchain-chroma"),
    ("langchain_huggingface", "langchain-huggingface"),
    ("sentence_transformers", "sentence-transformers"),
    ("chromadb", "chromadb"),
    ("streamlit", "streamlit"),
    ("dotenv", "python-dotenv"),
    ("pypdf", "pypdf"),
]


def main() -> int:
    problems = []

    print("=" * 62)
    print(" AI Agents Lab - environment check")
    print("=" * 62)

    # 1. Python version -----------------------------------------------------
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 9):
        print(f"[ok]   Python {version}")
    else:
        print(f"[FAIL] Python {version} is too old, install Python 3.11")
        problems.append("python")

    # 2. Packages -----------------------------------------------------------
    import importlib

    for module_name, package_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(module_name)
            print(f"[ok]   {package_name}")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {package_name} is not installed ({exc})")
            problems.append(package_name)

    if problems:
        print("\nInstall the missing pieces with:")
        print("    pip install -r requirements.txt")
        print("\nThen run this check again.")
        return 1

    # 3. Configuration ------------------------------------------------------
    try:
        from config import settings

        print("\nConfiguration")
        for key, value in settings.describe().items():
            print(f"       {key:18} {value}")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] could not load config.py: {exc}")
        return 1

    # 4. Sample documents ---------------------------------------------------
    from config import settings as cfg

    samples = sorted(cfg.data_dir.glob("*.md")) if cfg.data_dir.is_dir() else []
    if samples:
        print(f"\n[ok]   {len(samples)} sample documents in {cfg.data_dir}")
    else:
        print(f"\n[WARN] no sample documents in {cfg.data_dir}")

    # 5. Model server -------------------------------------------------------
    from llm.factory import check_llm_connection

    ok, message = check_llm_connection(cfg)
    print("\nModel server")
    if ok:
        print(f"[ok]   {message}")
    else:
        print(f"[WARN] {message}")
        if cfg.llm_provider == "ollama":
            print("       The UI will still start; it shows the same warning.")

    print("\n" + "=" * 62)
    if problems:
        print(" Fix the items marked FAIL, then run this again.")
        return 1
    print(" Everything the app needs is installed.")
    print(" Next:  streamlit run app.py")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
