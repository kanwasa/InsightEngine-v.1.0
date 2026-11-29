import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from .base import MLError


def evaluate_classification(
    y_true,
    y_pred
) -> dict:

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred
        ).tolist()
    }


def evaluate_regression(
    y_true,
    y_pred
) -> dict:

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    return {
        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred
            )
        ),

        "mse": float(mse),

        "rmse": float(np.sqrt(mse)),

        "r2_score": (
            float(r2_score(y_true, y_pred))
            if len(y_true) >= 2
            else None
        )
    }


def evaluate_model(
    y_true,
    y_pred,
    task: str
) -> dict:

    if task == "classification":
        return evaluate_classification(
            y_true,
            y_pred
        )

    if task == "regression":
        return evaluate_regression(
            y_true,
            y_pred
        )

    raise MLError(
        f"Unsupported task: {task}"
    )