"""EvidenceLab application package."""

import os
from pathlib import Path

__version__ = "0.1.0"

# Set the workspace cache before importing model libraries. Other installations
# without a workspace cache keep Hugging Face's normal user-level defaults.
WORKSPACE_HF_HOME = Path(__file__).resolve().parents[3] / ".cache" / "huggingface"
if (WORKSPACE_HF_HOME / "hub").is_dir():
    os.environ.setdefault("HF_HOME", str(WORKSPACE_HF_HOME))
