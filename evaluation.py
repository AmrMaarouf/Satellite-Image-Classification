import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def evaluate_model(model, X_test, y_test, class_names=None,
                   model_name="Model", plot_cm=True, save_cm_path=None):
    """
    Evaluate any model that has .predict() on the test set.
    Prints the metrics, shows the confusion matrix, and returns a dict
    so results of different models can be compared later.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    print(f"\n===== Evaluation: {model_name} =====")
    for k, v in metrics.items():
        if k != "model":
            print(f"{k:16s}: {v:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    if plot_cm:
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
        fig, ax = plt.subplots(figsize=(6, 6))
        disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
        ax.set_title(f"Confusion Matrix - {model_name}")
        plt.tight_layout()
        if save_cm_path:
            plt.savefig(save_cm_path, dpi=200)
        plt.show()

    return metrics
