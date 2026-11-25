import keras

import evaluate as evl
import models_regression as models
import preprocessing as pre
from classification import slug, train


def run(cfg, verbose=0):
    train_df, val_df, test_df = pre.preprocess(cfg, "regression")
    evl.report(
        "Regression (test set)",
        regression(train_df, val_df, test_df, cfg, verbose=verbose),
    )



def run_keras(model, loss, train_set, val_set, test_set, cfg, verbose=0):
    model, history = train(model, loss, train_set, val_set, cfg, metrics=["R2Score"], verbose=verbose)
    predictions = evl.predict_regression(model, test_set, verbose=verbose)

    return {
        "model": model,
        "history": history,
        "scores": [],
        "predictions": predictions,
        "metrics": evl.regression_metrics(test_set["y"], predictions),
    }


def plot_runs(runs, prefix, plot_dir):
    for name, run in runs.items():
        tag = f"{prefix}_{slug(name)}"
        if run["history"] is not None:
            evl.plot_history(
                run["history"],
                plot_dir / f"history_{tag}.pdf",
                title=f"Metriken über Epochen {name}",
            )
            evl.plot_weights(run["model"], plot_dir / f"weights_{tag}.pdf")



def regression(train_df, val_df, test_df, cfg, verbose=0):
    runs = {}

    blosum_sets = pre.sequence_features(train_df, val_df, test_df, cfg.seq_len, "blosum", label_col="log_value")
    runs["Regression dense (blosum)"] = run_keras(
        models.blosum_regression_model(
            cfg.seq_len, blosum_sets[0]["x"].shape[-1]
        ),
        keras.losses.MeanSquaredError(),
        *blosum_sets,
        cfg,
        verbose=verbose,
    )

    plot_runs(
        runs,
        "regression",
        cfg.plot_dir,
    )

    return {name: run["metrics"] for name, run in runs.items()}
