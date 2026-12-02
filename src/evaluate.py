import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    matthews_corrcoef,
    mean_absolute_error,
    precision_recall_curve,
    r2_score,
    roc_curve,
    root_mean_squared_error,
)

FIGSIZE = (8, 5)


def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def regression_metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }


def predict_regression(model, test_set, verbose=None):
    kwargs = {} if verbose is None else {"verbose": verbose}
    predictions = model.predict(test_set["x"], **kwargs)
    return np.asarray(predictions).ravel()


def predict_keras(model, test_set, multiclass=False, verbose=0):
    probabilities = model.predict(test_set["x"], verbose=verbose)
    if multiclass:
        return probabilities, probabilities.argmax(axis=1)
    probabilities = probabilities.ravel()
    return probabilities, (probabilities >= 0.5).astype(int)


def predict_sklearn(model, test_set, multiclass=False, positive_label=1):
    probabilities = model.predict_proba(test_set["x"])
    predictions = model.classes_[probabilities.argmax(axis=1)]
    if multiclass:
        return probabilities, predictions
    column = list(model.classes_).index(positive_label)
    return probabilities[:, column], predictions


def evaluate_keras(model, test_set, multiclass=False, verbose=0):
    _, predictions = predict_keras(model, test_set, multiclass, verbose)
    return metrics(test_set["y"], predictions)


def evaluate_sklearn(model, test_set, multiclass=False):
    _, predictions = predict_sklearn(model, test_set, multiclass)
    return metrics(test_set["y"], predictions)


def results_table(results):
    return pd.DataFrame(results).T.round(4)


def report(title, results):
    print(f"\n{title}")
    print(results_table(results).to_string())


def save(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_roc(curves, path, title="Receiver operating characteristic"):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for label, (y_true, y_score) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, lw=1.0, label=f"{label}, AUC={auc(fpr, tpr):.2f}")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    ax.grid()
    save(path)


def plot_pr(curves, path, title="PR curve"):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    baseline = None
    for label, (y_true, y_score) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ax.plot(recall, precision, lw=1.0, label=f"{label}, AUC={auc(recall, precision):.2f}")
        baseline = np.mean(y_true)
    if baseline is not None:
        ax.plot([0, 1], [baseline, baseline], color="navy", lw=2, linestyle="--")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    ax.grid()
    save(path)


def plot_history(history, path, title="Metriken über Epochen"):
    pd.DataFrame(history.history).plot(figsize=FIGSIZE)
    plt.grid()
    plt.title(title, loc="center")
    plt.xlabel("Epochen")
    plt.ylabel("Metriken")
    save(path)


def plot_confusion_matrix(y_true, y_pred, path, display_labels=None, title="Confusion Matrix"):
    matrix = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=display_labels
    )
    display.plot(cmap=plt.cm.magma)
    plt.title(title)
    save(path)
    return matrix


def confusion_counts(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def plot_predictions(y_true, y_pred, path, title="Vorhersage gegen Messwert", unit="log10(MIC)"):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(y_true, y_pred, s=8, alpha=0.5)
    limits = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
    ax.plot(limits, limits, color="navy", lw=2, linestyle="--")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xlabel(f"Messwert [{unit}]")
    ax.set_ylabel(f"Vorhersage [{unit}]")
    ax.set_title(title)
    ax.grid()
    save(path)


def plot_residuals(y_true, y_pred, path, title="Residuen", unit="log10(MIC)"):
    residuals = np.asarray(y_pred) - np.asarray(y_true)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(y_true, residuals, s=8, alpha=0.5)
    ax.axhline(0.0, color="navy", lw=2, linestyle="--")
    ax.set_xlabel(f"Messwert [{unit}]")
    ax.set_ylabel(f"Residuum [{unit}]")
    ax.set_title(title)
    ax.grid()
    save(path)


def first_weighted_layer(model):
    for layer in model.layers:
        if layer.get_weights():
            return layer
    return None


def plot_weights(model, path, layer_name=None, bins=100, title="Gewichtsverteilung"):
    layer = model.get_layer(layer_name) if layer_name else first_weighted_layer(model)
    if layer is None:
        return
    weights = layer.get_weights()[0]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(weights.flatten(), bins=bins)
    ax.set_xlabel("Gewicht")
    ax.set_ylabel("Häufigkeit")
    ax.set_title(f"{title} ({layer.name})")
    ax.grid()
    save(path)