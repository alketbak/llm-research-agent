import os
import sys
from pathlib import Path

# agent.py reads the keys when it is imported and main.py answers 503 when one
# is missing, so dummy keys must be in the environment before any test module
# imports agent or main. Setting them first also keeps load_dotenv from loading
# real keys from a local .env. All LLM and search calls in the tests are
# mocked; these keys are never used.
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
