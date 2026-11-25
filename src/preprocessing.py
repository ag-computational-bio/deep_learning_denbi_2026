import numpy as np
import pandas as pd
from scoring_matrices import ScoringMatrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ONE_HOT_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
PAD_CHARACTER = "X"
MIN_LEN = 5


def preprocess(cfg, task):
    amps = load_table(
        cfg.data_dir / cfg.amp_file, ["sequence", "value", "bacterium"] + cfg.descriptors, cfg.seq_len
    )

    if task == "binary":
        nonamps = load_table(
            cfg.data_dir / cfg.nonamp_file, ["sequence"] + cfg.descriptors, cfg.seq_len
        )
        df = build_binary_dataset(
            amps, nonamps, cfg.descriptors, cfg.active_max, cfg.inactive_min
        )
        label_col = "label"
    elif task == "multiclass":
        df = build_multiclass_dataset(amps, cfg.descriptors, cfg.mic_bins)
        label_col = "label"
    elif task == "regression":
        df = build_regression_dataset(amps, cfg.regression_max, cfg.regression_bacterium)
        label_col = "log_value"
    else:
        raise ValueError(f"Unknown task: {task}")

    print(f"\n{task} dataset: {len(df)} sequences")
    if label_col == "label":
        print(df["label"].value_counts().sort_index().to_string())

    train_df, val_df, test_df = split_data(
        df, label_col, cfg.val_size, cfg.test_size, cfg.seed,
        stratify=(task != "regression"),
    )
    check_split(train_df, val_df, test_df)
    return train_df, val_df, test_df


def load_table(path, columns, max_len, min_len=MIN_LEN):
    df = pd.read_csv(path, sep="\t", usecols=columns)
    df["sequence"] = clean_sequences(df["sequence"])
    lengths = df["sequence"].str.len()
    df = df[(lengths >= min_len) & (lengths <= max_len)]
    return df.reset_index(drop=True)


def clean_sequences(sequences, alphabet=ONE_HOT_ALPHABET):
    return sequences.str.strip().str.upper().str.replace(
        f"[^{alphabet}]", PAD_CHARACTER, regex=True
    )


def build_binary_dataset(amps, nonamps, descriptors, active_max, inactive_min):
    active = amps[(amps["value"] > 0.0) & (amps["value"] <= active_max)].assign(label=1)
    inactive = amps[amps["value"] >= inactive_min].assign(label=0)
    columns = ["sequence", "label"] + descriptors

    df = pd.concat(
        [active[columns], inactive[columns], nonamps.assign(label=0)[columns]],
        ignore_index=True,
    )
    df = df.drop_duplicates(subset=["sequence", "label"])
    df = df[df.groupby("sequence")["label"].transform("nunique") == 1]
    df = df.drop_duplicates(subset=["sequence"])
    return df.reset_index(drop=True)


def build_multiclass_dataset(amps, descriptors, bins):
    df = aggregate_by_sequence(amps, descriptors, bins[0], bins[-1])
    df["label"] = pd.cut(
        df["value"], bins=bins, labels=False, include_lowest=True
    )
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype("int64")

    return df[["sequence", "label", "value"] + descriptors]


def build_regression_dataset(amps, value_max: float, regression_bacterium: str):
    df = amps[(amps["value"] > 0.0) & (amps["value"] <= value_max) & (amps["bacterium"] == regression_bacterium)].copy()
    df["log_value"] = np.log10(df["value"])
    return df[["sequence", "log_value"]]


def aggregate_by_sequence(amps, descriptors, value_min, value_max):
    df = amps[(amps["value"] > value_min) & (amps["value"] <= value_max)].copy()
    df["log_value"] = np.log10(df["value"])
    df = (
        df.groupby("sequence")
        .agg({"log_value": "mean", **{d: "first" for d in descriptors}})
        .reset_index()
    )
    df["value"] = 10.0 ** df["log_value"]
    return df.drop(columns="log_value")


def split_data(df, label_col, val_size, test_size, seed, stratify=True):
    rest, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df[label_col] if stratify else None,
        random_state=seed,
    )
    train, val = train_test_split(
        rest,
        test_size=val_size / (1.0 - test_size),
        stratify=rest[label_col] if stratify else None,
        random_state=seed,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def check_split(train_df, val_df, test_df, seq_col="sequence"):
    sets = {
        "train/val": (set(train_df[seq_col]), set(val_df[seq_col])),
        "train/test": (set(train_df[seq_col]), set(test_df[seq_col])),
        "val/test": (set(val_df[seq_col]), set(test_df[seq_col])),
    }
    for name, (a, b) in sets.items():
        shared = len(a & b)
        if shared:
            print(f"WARNUNG: {shared} identische Sequenzen in {name}")


def descriptor_features(train_df, val_df, test_df, descriptors, label_col="label"):
    scaler = MinMaxScaler().fit(train_df[descriptors])
    return tuple(
        {
            "x": scaler.transform(df[descriptors]).astype("float32"),
            "y": df[label_col].to_numpy(),
        }
        for df in (train_df, val_df, test_df)
    )


def encode_one_hot(sequences, seq_len, alphabet=ONE_HOT_ALPHABET):
    index = {aa: i for i, aa in enumerate(alphabet)}
    matrix = np.zeros((len(sequences), seq_len, len(alphabet)), dtype="float32")
    matrix[:, :, index[PAD_CHARACTER]] = 1.0
    for i, sequence in enumerate(sequences):
        for j, aa in enumerate(sequence[:seq_len]):
            matrix[i, j, index[PAD_CHARACTER]] = 0.0
            matrix[i, j, index[aa]] = 1.0
    return matrix


def encode_blosum(sequences, seq_len, scoring_matrix="BLOSUM62", scale=10.0):
    smatrix = ScoringMatrix.from_name(scoring_matrix)
    alphabet = smatrix.alphabet
    vectors = {aa: np.asarray(smatrix[aa], dtype="float32") / scale for aa in alphabet}
    pad = vectors.get(PAD_CHARACTER, np.zeros(len(alphabet), dtype="float32"))
    matrix = np.zeros((len(sequences), seq_len, len(alphabet)), dtype="float32")
    matrix[:, :] = pad
    for i, sequence in enumerate(sequences):
        for j, aa in enumerate(sequence[:seq_len]):
            matrix[i, j, :] = vectors.get(aa, pad)
    return matrix


ENCODERS = {
    "one_hot": encode_one_hot,
    "blosum": encode_blosum,
}


def sequence_features(
    train_df, val_df, test_df, seq_len, encoding, label_col="label", seq_col="sequence"
):
    encoder = ENCODERS[encoding]
    return tuple(
        {
            "x": encoder(df[seq_col].to_numpy(), seq_len),
            "y": df[label_col].to_numpy(),
        }
        for df in (train_df, val_df, test_df)
    )