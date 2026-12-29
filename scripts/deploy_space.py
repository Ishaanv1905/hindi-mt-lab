"""Deploy the Gradio demo to a Hugging Face ZeroGPU Space.

Usage (after ``hf auth login`` with a write token, and after pushing the commit to GitHub):
    python scripts/deploy_space.py --space your-username/hindi-mt-stress-test

The Space runs on ZeroGPU: free accounts (verified email, older than 30 days) can host two
ZeroGPU Spaces, while Gradio Spaces on plain CPU need a paid plan. The Space gets ``app/app.py``
as ``app.py``, a Space README, the stress cases and the saved stress results. Its
``requirements.txt`` installs this package from GitHub at the current commit, so the Space runs
exactly the code that is checked out here.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/Ishaanv1905/hindi-mt-stress-test"
GRADIO_VERSION = "6.34.0"

SPACE_README = """---
title: English→Hindi MT stress test
emoji: 🔤
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: {gradio}
python_version: "3.12"
app_file: app.py
license: mit
short_description: Where do English→Hindi translation systems fail?
---

Demo for [hindi-mt-stress-test]({repo}) at commit `{commit}`: translate with the
from-scratch Transformer, NLLB-200 and Gemma 3 side by side, and browse every system's saved
stress-test outputs.

Gemma 3 is a gated model: add a Space secret `HF_TOKEN` (a read token from an account that has
accepted its licence) for it to load.
"""

ZEROGPU = "zero-a10g"  # the hardware name of ZeroGPU

# ZeroGPU supports a fixed list of PyTorch versions; 2.11.0 is on it and is what the Kaggle runs
# used.
REQUIREMENTS = """torch==2.11.0
spaces
hindimt[models] @ git+{repo}@{commit}
"""


def current_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--", "src", "app", "stress_tests", "results/stress"):
        raise SystemExit("commit your changes first: the Space installs the committed code")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit(f"push {commit[:8]} to GitHub first: the Space installs it from there")
    return commit


def stage(directory: Path, commit: str) -> None:
    shutil.copy(ROOT / "app" / "app.py", directory / "app.py")
    shutil.copytree(ROOT / "stress_tests", directory / "stress_tests")
    shutil.copytree(ROOT / "results" / "stress", directory / "results" / "stress")
    readme = SPACE_README.format(gradio=GRADIO_VERSION, repo=REPO_URL, commit=commit[:8])
    (directory / "README.md").write_bytes(readme.encode("utf-8"))
    requirements = REQUIREMENTS.format(repo=REPO_URL, commit=commit)
    (directory / "requirements.txt").write_bytes(requirements.encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", required=True, help="e.g. your-username/hindi-mt-stress-test")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    commit = current_commit()
    api = HfApi()
    api.create_repo(
        args.space,
        repo_type="space",
        space_sdk="gradio",
        space_hardware=ZEROGPU,
        exist_ok=True,
    )
    # create_repo leaves an existing Space's hardware alone, so move it to ZeroGPU here.
    if api.get_space_runtime(args.space).requested_hardware != ZEROGPU:
        api.request_space_hardware(args.space, ZEROGPU)
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp), commit)
        api.upload_folder(
            folder_path=tmp,
            repo_id=args.space,
            repo_type="space",
            commit_message=f"Deploy {commit[:8]}",
            delete_patterns=["results/**", "stress_tests/**"],
        )
    print(f"deployed {commit[:8]} to https://huggingface.co/spaces/{args.space}")
    print("Gemma 3 is gated: add a read token as the Space secret HF_TOKEN for it to load.")


if __name__ == "__main__":
    main()
