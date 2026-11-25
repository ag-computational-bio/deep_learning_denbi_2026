import re

import keras

import evaluate as evl
import models_classification as models
import preprocessing as pre

BINARY_LABELS = ["Negativ", "Positiv"]
MIC_LABELS = ["highly active", "active", "medium", "weak", "very weak"]

def run(cfg, verbose=0):
    train_df, val_df, test_df = pre.preprocess(cfg, "binary")
    evl.report(
        "Binary classification (test set)",
        binary(train_df, val_df, test_df, cfg, verbose=verbose),
    )

    train_df, val_df, test_df = pre.preprocess(cfg, "multiclass")
    evl.report(
        "Multiclass classification (test set)",
        multiclass(train_df, val_df, test_df, len(cfg.mic_bins) - 1, cfg, verbose=verbose),
    )


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def train(model, loss, train_set, val_set, cfg, metrics=None, verbose=0):
    if metrics is None:
        metrics = ["accuracy"]

    model.compile(
        loss=loss,
        optimizer=keras.optimizers.Adam(cfg.learning_rate),
        metrics=metrics,
    )
    history = model.fit(
        x=train_set["x"],
        y=train_set["y"],
        validation_data=(val_set["x"], val_set["y"]),
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        shuffle=True,
        verbose=verbose,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=cfg.patience,
                restore_best_weights=True,
                mode="min",
            )
        ],
    )
    return model, history


def run_random_forest(train_set, val_set, test_set, cfg, multiclass=False):
    model = models.random_forest(seed=cfg.seed)
    model.fit(train_set["x"], train_set["y"])
    scores, predictions = evl.predict_sklearn(model, test_set, multiclass)
    return {
        "model": model,
        "history": None,
        "scores": scores,
        "predictions": predictions,
        "metrics": evl.metrics(test_set["y"], predictions),
    }


def run_keras(model, loss, train_set, val_set, test_set, cfg, multiclass=False, verbose=0):
    model, history = train(model, loss, train_set, val_set, cfg, verbose=verbose)
    scores, predictions = evl.predict_keras(model, test_set, multiclass, verbose)
    return {
        "model": model,
        "history": history,
        "scores": scores,
        "predictions": predictions,
        "metrics": evl.metrics(test_set["y"], predictions),
    }


def plot_runs(runs, y_true, prefix, display_labels, plot_dir, multiclass=False):
    for name, run in runs.items():
        tag = f"{prefix}_{slug(name)}"
        evl.plot_confusion_matrix(
            y_true,
            run["predictions"],
            plot_dir / f"confusion_matrix_{tag}.pdf",
            display_labels=display_labels,
            title=f"Confusion Matrix {name}",
        )
        if run["history"] is not None:
            evl.plot_history(
                run["history"],
                plot_dir / f"history_{tag}.pdf",
                title=f"Metriken über Epochen {name}",
            )
            evl.plot_weights(run["model"], plot_dir / f"weights_{tag}.pdf")

    if not multiclass:
        curves = {name: (y_true, run["scores"]) for name, run in runs.items()}
        evl.plot_roc(curves, plot_dir / f"roc_curve_{prefix}.pdf")
        evl.plot_pr(curves, plot_dir / f"pr_curve_{prefix}.pdf")


def binary(train_df, val_df, test_df, cfg, verbose=0):
    runs = {}

    descriptor_sets = pre.descriptor_features(train_df, val_df, test_df, cfg.descriptors)
    runs["RF (descriptors)"] = run_random_forest(*descriptor_sets, cfg)
    runs["Dense (descriptors)"] = run_keras(
        models.binary_descriptor_classifier(len(cfg.descriptors)),
        keras.losses.BinaryCrossentropy(),
        *descriptor_sets,
        cfg,
        verbose=verbose,
    )

    for encoding in ("one_hot", "blosum"):
        sets = pre.sequence_features(train_df, val_df, test_df, cfg.seq_len, encoding)
        runs[f"Dense ({encoding})"] = run_keras(
            models.binary_sequence_classifier(cfg.seq_len, sets[0]["x"].shape[-1], encoding),
            keras.losses.BinaryCrossentropy(),
            *sets,
            cfg,
            verbose=verbose,
        )

    y_true = descriptor_sets[-1]["y"]
    plot_runs(runs, y_true, "binary", BINARY_LABELS, cfg.plot_dir)
    for name, run in runs.items():
        print(f"{name}: {evl.confusion_counts(y_true, run['predictions'])}")

    return {name: run["metrics"] for name, run in runs.items()}


def multiclass(train_df, val_df, test_df, n_classes, cfg, verbose=0):
    runs = {}

    descriptor_sets = pre.descriptor_features(train_df, val_df, test_df, cfg.descriptors)
    runs["RF (descriptors)"] = run_random_forest(*descriptor_sets, cfg, multiclass=True)

    blosum_sets = pre.sequence_features(train_df, val_df, test_df, cfg.seq_len, "blosum")
    runs["Dense (blosum)"] = run_keras(
        models.multiclass_sequence_classifier(
            cfg.seq_len, blosum_sets[0]["x"].shape[-1], n_classes
        ),
        keras.losses.SparseCategoricalCrossentropy(),
        *blosum_sets,
        cfg,
        multiclass=True,
        verbose=verbose,
    )

    plot_runs(
        runs,
        descriptor_sets[-1]["y"],
        "multiclass",
        MIC_LABELS[:n_classes],
        cfg.plot_dir,
        multiclass=True,
    )

    return {name: run["metrics"] for name, run in runs.items()}