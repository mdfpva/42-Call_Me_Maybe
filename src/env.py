"""Project-local cache configuration for uv and Hugging Face."""

import os
from pathlib import Path

__all__ = ["ProjectEnv"]


class ProjectEnv:
    """Point tool caches at the project instead of the home directory."""

    @staticmethod
    def project_root() -> Path:
        """Return the repository root."""
        return Path(__file__).resolve().parent.parent

    @classmethod
    def configure(cls) -> None:
        """Create project-local cache directories and export their paths."""
        cache = cls.project_root() / ".cache"
        values = {
            "UV_CACHE_DIR": cache / "uv",
            "UV_PYTHON_INSTALL_DIR": cache / "uv-python",
            "HF_HOME": cache / "huggingface",
            "HF_HUB_CACHE": cache / "huggingface" / "hub",
            "HUGGINGFACE_HUB_CACHE": cache / "huggingface" / "hub",
            "TMPDIR": cache / "tmp",
        }
        for name, path in values.items():
            path.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(name, str(path))
