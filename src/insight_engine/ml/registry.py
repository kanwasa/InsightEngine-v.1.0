import json
import re
import shutil
import platform
import tempfile

from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy
from importlib.metadata import version

import joblib

from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .base import MLError


class ModelRegistry:

    def __init__(
        self,
        registry_path: str | Path = "models"
    ) -> None:

        self.registry_path = Path(
            registry_path
        ).resolve()

        self.registry_path.mkdir(
            parents=True,
            exist_ok=True
        )


    def _get_model_path(
        self,
        model_name: str
    ) -> Path:

        if not isinstance(model_name, str):
            raise MLError(
                "Model name must be a string"
            )

        if not re.fullmatch(
            r"[A-Za-z0-9_-]{1,100}",
            model_name
        ):
            raise MLError(
                "Invalid model name. Use letters, "
                "numbers, underscores or hyphens"
            )

        if model_name.upper() in {
            "CON", "PRN", "AUX", "NUL",
            *[f"COM{i}" for i in range(1, 10)],
            *[f"LPT{i}" for i in range(1, 10)]
        }:
            raise MLError(
                "Reserved model name"
            )

        model_path = (
            self.registry_path / model_name
        )

        if model_path.is_symlink():
            raise MLError(
                "Symbolic links are not allowed"
            )

        return model_path


    def _get_library_versions(self) -> dict:

        return {
            "python": platform.python_version(),
            "pandas": version("pandas"),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "scikit-learn": version("scikit-learn"),
            "joblib": version("joblib")
        }


    def save(
        self,
        model_name: str,
        training_result: dict
    ) -> dict:

        model_path = self._get_model_path(
            model_name
        )

        if model_path.exists():
            raise MLError(
                f"Model already exists: {model_name}"
            )

        required_keys = {
            "pipeline",
            "config",
            "feature_schema",
            "dataset",
            "metrics",
            "timing"
        }

        missing_keys = (
            required_keys - training_result.keys()
        )

        if missing_keys:
            raise MLError(
                f"Missing training result fields: "
                f"{sorted(missing_keys)}"
            )

        pipeline = training_result["pipeline"]

        if not isinstance(pipeline, Pipeline):
            raise MLError(
                "Expected a scikit-learn Pipeline"
            )

        try:
            check_is_fitted(pipeline)

        except Exception as error:
            raise MLError(
                "Pipeline must be fitted before saving"
            ) from error

        metadata = {
            "artifact_version": 1,
            "model_name": model_name,

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "library_versions": (
                self._get_library_versions()
            )
        }

        for key in required_keys - {"pipeline"}:

            metadata[key] = deepcopy(
                training_result[key]
            )

        temp_path = Path(
            tempfile.mkdtemp(
                prefix=".tmp_",
                dir=self.registry_path
            )
        )

        try:

            joblib.dump(
                pipeline,
                temp_path / "pipeline.joblib"
            )

            with open(
                temp_path / "metadata.json",
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    metadata,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False
                )

            if model_path.exists():
                raise MLError(
                    f"Model already exists: {model_name}"
                )

            temp_path.rename(model_path)

        except Exception as error:

            shutil.rmtree(
                temp_path,
                ignore_errors=True
            )

            raise MLError(
                f"Model saving failed: {error}"
            ) from error

        return metadata


    def list_models(self) -> list[str]:

        return sorted([
            path.name

            for path in self.registry_path.iterdir()

            if path.is_dir()

            and not path.is_symlink()

            and not path.name.startswith(".")

            and (path / "pipeline.joblib").is_file()

            and (path / "metadata.json").is_file()
        ])


    def get_metadata(
        self,
        model_name: str
    ) -> dict:

        model_path = self._get_model_path(
            model_name
        )

        metadata_path = (
            model_path / "metadata.json"
        )

        if (
            not metadata_path.is_file()
            or metadata_path.is_symlink()
        ):
            raise MLError(
                f"Model metadata not found: "
                f"{model_name}"
            )

        try:

            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

        except Exception as error:

            raise MLError(
                f"Metadata loading failed: {error}"
            ) from error

        if (
            not isinstance(metadata, dict)
            or metadata.get("model_name") != model_name
            or metadata.get("artifact_version") != 1
        ):
            raise MLError(
                "Invalid or unsupported model metadata"
            )

        return metadata


    def _validate_versions(
        self,
        metadata: dict
    ) -> None:

        saved_versions = metadata.get(
            "library_versions",
            {}
        )

        current_versions = (
            self._get_library_versions()
        )

        mismatches = {}

        for library, current in (
            current_versions.items()
        ):

            saved = saved_versions.get(library)

            if saved != current:

                mismatches[library] = {
                    "saved": saved,
                    "current": current
                }

        if mismatches:

            raise MLError(
                f"Library version mismatch: "
                f"{mismatches}"
            )


    def load(
        self,
        model_name: str,
        *,
        trusted: bool = False
    ) -> dict:

        if trusted is not True:

            raise MLError(
                "Explicit trust is required before "
                "loading a Joblib artifact"
            )

        model_path = self._get_model_path(
            model_name
        )

        metadata = self.get_metadata(
            model_name
        )

        self._validate_versions(metadata)

        pipeline_path = (
            model_path / "pipeline.joblib"
        )

        if (
            not pipeline_path.is_file()
            or pipeline_path.is_symlink()
        ):

            raise MLError(
                f"Pipeline not found: {model_name}"
            )

        try:

            pipeline = joblib.load(
                pipeline_path
            )

            if not isinstance(pipeline, Pipeline):

                raise MLError(
                    "Invalid pipeline artifact"
                )

            check_is_fitted(pipeline)

        except Exception as error:

            raise MLError(
                f"Pipeline loading failed: {error}"
            ) from error

        return {
            "pipeline": pipeline,
            "metadata": metadata
        }