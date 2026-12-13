import numpy as np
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
                   model_name="Model", plot_cm=True, save_cm_path=None,
                   normalize="true", show_worst=5):
    """
    Evaluate any model that has .predict() on the test set.
    Prints metrics and classification report, lists the weakest classes,
    plots an auto-sized confusion matrix, and returns a metrics dict.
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

    if show_worst:
        if class_names is not None:
            labels = np.arange(len(class_names))
            names = class_names
        else:
            labels = np.unique(np.concatenate([y_test, y_pred]))
            names = [str(lbl) for lbl in labels]
        f1s = f1_score(y_test, y_pred, labels=labels, average=None, zero_division=0)
        print(f"Weakest {show_worst} classes (f1):")
        for i in np.argsort(f1s)[:show_worst]:
            print(f"  {names[i]:25s} {f1s[i]:.3f}")

    if plot_cm:
        cm = confusion_matrix(y_test, y_pred, normalize=normalize)
        n = cm.shape[0]
        side = max(7, 0.38 * n)
        fig, ax = plt.subplots(figsize=(side, side))
        disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
        disp.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=90,
            include_values=(n <= 15),
            values_format=".2f" if normalize else "d",
        )
        ax.tick_params(labelsize=max(6, 11 - n // 8))
        ax.set_title(f"Confusion Matrix - {model_name}")
        plt.tight_layout()
        if save_cm_path:
            plt.savefig(save_cm_path, dpi=200)
        plt.show()

    return metrics
