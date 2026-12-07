import re
from pathlib import Path

import reference_finder

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (REPO_ROOT / "Dockerfile").read_text()
REQUIREMENTS = (REPO_ROOT / "requirements.txt").read_text()
DOCKERIGNORE = (REPO_ROOT / ".dockerignore").read_text().split()


def test_dockerfile_bakes_the_model_the_code_loads():
    model = reference_finder.EMBEDDING_MODEL
    assert f"SentenceTransformer('{model}')" in DOCKERFILE


def test_dockerfile_installs_the_pinned_torch_from_the_cpu_index():
    pin = re.search(r"^torch==(\S+)$", REQUIREMENTS, re.MULTILINE).group(1)
    expected = f"torch=={pin} --index-url https://download.pytorch.org/whl/cpu"
    assert expected in DOCKERFILE
    # The CPU build must be installed before requirements.txt, so pip sees
    # torch as already satisfied instead of fetching the CUDA build.
    assert DOCKERFILE.index(expected) < DOCKERFILE.index("-r requirements.txt")


def test_dockerignore_keeps_secrets_and_local_files_out_of_the_image():
    for entry in [".env", ".git/", "venv/", ".claude/"]:
        assert entry in DOCKERIGNORE
