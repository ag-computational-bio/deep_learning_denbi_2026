from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler


def preprocess(cfg, task="binary"):
    if task == "binary":
        df, label_col = build_binary(cfg), "label"
    elif task == "multiclass":
        df, label_col = build_multiclass(cfg), "label"
    elif task == "regression":
        df, label_col = build_regression(cfg), "log_value"
    else:
        raise ValueError(f"Unknown task: {task}")

    train, val, test = split_grouped(df, label_col, cfg)
    train, val, test = scale_descriptors(train, val, test)
    train, val, test = encode_sequences(train, val, test, cfg)
    balance(train, val, test, label_col)
    return train, val, test


def build_binary(cfg) -> pd.DataFrame:
    amp, non = load_df(cfg.data_dir / cfg.amp_file, cfg.data_dir / cfg.nonamp_file)
    amp = amp[(amp["value"] > 0.0) & (amp["value"] <= cfg.active_max)]  # load only active AMPs with 0 < MIC <= 35
    non = non.filter(cond=~non["sequence"].isin(amp["sequence"]))  # drop UniProt peptides which are present in the GRAMPA database
    amp, non = add_labels(amp, non)
    amp, non = resolve_conflicts(amp, non)
    df = pd.concat([amp, non], ignore_index=True)
    df = drop_constant_columns(df)
    return select_scope(df)


def build_multiclass(cfg):
    amp, _ = load_df(cfg.data_dir / cfg.amp_file, cfg.data_dir / cfg.nonamp_file)
    # df = pd.concat([amp[bin] for bin in [amp["value"].between(cfg.mic_bins[i], cfg.mic_bins[i+1], inclusive="left") for i in range(len(cfg.mic_bins) - 1)]], ignore_index=True)
    amp["label"] = pd.cut(
        amp["value"], bins=cfg.mic_bins, labels=False, include_lowest=True, right=False, precision=0
    )
    amp = amp.dropna(subset=["label"])
    amp["value"] = amp["value"].astype(int)
    amp = drop_constant_columns(amp)
    return amp[["sequence", "label"] + cfg.descriptors]


def build_regression(cfg) -> pd.DataFrame:
    amp, _ = load_df(cfg.data_dir / cfg.amp_file, cfg.data_dir / cfg.nonamp_file)
    amp = amp[
        (amp["value"] > 0.0)
        & (amp["value"] <= cfg.regression_max)
        & (amp["bacterium"] == cfg.regression_bacterium)
        ].copy()
    amp["log_value"] = np.log10(amp["value"])
    amp = drop_constant_columns(amp)
    return amp.drop(columns=["bacterium", "value", "unit"], errors="ignore")


# 1. Load the df
def load_df(amp_file: Path, non_file: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    amp = pd.read_csv(amp_file, sep="\t")
    non = pd.read_csv(non_file, sep="\t")
    return amp, non


# 2. Create the Label
def add_labels(amp: pd.DataFrame, non: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    amp["label"] = 1
    non["label"] = 0
    return amp, non


# 3. Resolve conflicts
def resolve_conflicts(amp: pd.DataFrame, non: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    conflicts = set(amp["sequence"]) & set(non["sequence"])
    print(f"{len(conflicts)} sequences in both files -- dropped from both")
    amp = amp[~amp["sequence"].isin(conflicts)]
    non = non[~non["sequence"].isin(conflicts)]
    return amp, non


# 4. Handle constant columns
def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[:, df.nunique(dropna=True) > 1]


# 5. Select Scope - Classification
def select_scope(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["bacterium", "value", "log_value"], errors="ignore")


# 6. Split -- grouped by sequence, train/val/test
def split_grouped(df: pd.DataFrame, label_col: str, cfg):
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg.test_size, random_state=cfg.seed)
    rest_idx, test_idx = next(gss.split(df, df[label_col], groups=df["sequence"]))
    rest, test = df.iloc[rest_idx].copy(), df.iloc[test_idx].copy()

    inner = cfg.val_size / (1.0 - cfg.test_size)
    gss = GroupShuffleSplit(n_splits=1, test_size=inner, random_state=cfg.seed)
    train_idx, val_idx = next(gss.split(rest, rest[label_col], groups=rest["sequence"]))
    return rest.iloc[train_idx].copy(), rest.iloc[val_idx].copy(), test


# 7. Scale
def scale_descriptors(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    descriptors = [c for c in train.columns if c not in ["sequence", "label", "log_value"]]
    scaler = MinMaxScaler().fit(train[descriptors])
    train[descriptors] = scaler.transform(train[descriptors])
    test[descriptors] = scaler.transform(test[descriptors])
    val[descriptors] = scaler.transform(val[descriptors])

    return train, val, test


# 8. Encode sequences
def encode_sequences(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, cfg):
    cfg.seq_len = int(np.percentile(train["sequence"].str.len(), 95))
    return tuple(attach_codes(df, cfg.seq_len) for df in (train, val, test))


def attach_codes(df: pd.DataFrame, max_len: int) -> pd.DataFrame:
    index = {aa: i + 1 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
    codes = np.zeros((len(df), max_len), dtype=np.int8)
    for row, seq in enumerate(df["sequence"]):
        for pos, aa in enumerate(seq[:max_len]):
            codes[row, pos] = index.get(aa, 0)
    names = [f"pos_{i}" for i in range(max_len)]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(codes, columns=names)], axis=1)


# 9. Balancing
def balance(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, label_col: str) -> None:
    print(f"train {len(train)} | val {len(val)} | test {len(test)}")
    if label_col == "label":
        print(f"train: {train[label_col].mean():.1%} positive")
    check_split(train, val, test)


def check_split(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    pairs = {"train/val": (train, val), "train/test": (train, test), "val/test": (val, test)}
    for name, (a, b) in pairs.items():
        shared = len(set(a["sequence"]) & set(b["sequence"]))
        if shared:
            print(f"WARNING: {shared} identical sequences in {name}")


# Select features
def descriptor_features(train_df, val_df, test_df, descriptors, label_col="label"):
    return tuple(
        {"x": df[descriptors].to_numpy("float32"), "y": df[label_col].to_numpy()} for df in (train_df, val_df, test_df))


def sequence_features(train_df, val_df, test_df, seq_len, encoding, label_col="label"):
    lookup = one_hot_lookup() if encoding == "one_hot" else blosum_lookup()
    positions = [c for c in train_df.columns if c.startswith("pos_")]
    return tuple(
        {
            "x": lookup[df[positions].to_numpy()].astype("float32"),
            "y": df[label_col].to_numpy(),
        }
        for df in (train_df, val_df, test_df)
    )


# ToDo Select needed

def one_hot_lookup() -> np.ndarray:
    table = np.eye(len("ACDEFGHIKLMNPQRSTVWY") + 1, dtype="float32")
    table[0] = 0.0
    return table


def blosum_lookup(name="BLOSUM62", scale=10.0) -> np.ndarray:
    from scoring_matrices import ScoringMatrix

    matrix = ScoringMatrix.from_name(name)
    table = np.zeros((len("ACDEFGHIKLMNPQRSTVWY") + 1, len(matrix.alphabet)), dtype="float32")
    for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY"):
        table[i + 1] = np.asarray(matrix[aa], dtype="float32") / scale
    return table
