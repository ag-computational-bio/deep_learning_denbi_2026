#!/usr/bin/env python3

from dataclasses import dataclass, field
from pathlib import Path

import keras

import classification
import regression

DATA_DIR = Path("data")
PLOT_DIR = Path("plots")
AMP_FILE = "grampa_dedup_active_amps.tsv.gz"
NONAMP_FILE = "uniprot.bacteria.nonAMP.tsv.gz"

DESCRIPTORS = [
    "aidx", "boman", "charge", "hm", "hp", "iep", "iidx", "mol",
    "VHSE_1", "VHSE_2", "VHSE_3", "VHSE_4", "VHSE_5", "VHSE_6", "VHSE_7", "VHSE_8",
]


@dataclass
class Config:
    data_dir: Path = DATA_DIR
    plot_dir: Path = PLOT_DIR
    amp_file: str = AMP_FILE
    nonamp_file: str = NONAMP_FILE

    seq_len: int = 50
    active_max: float = 35.0
    inactive_min: float = 100.0
    mic_bins: list = field(default_factory=lambda: [0.0, 10.0, 32.0, 50.0, 100.0, 200.0])
    regression_max: float = 200.0
    regression_bacterium: str = "E. coli"

    val_size: float = 0.2
    test_size: float = 0.1
    seed: int = 42

    epochs: int = 100
    batch_size: int = 64
    patience: int = 3
    learning_rate: float = 1e-4

    descriptors: list = field(default_factory=lambda: list(DESCRIPTORS))


def main(cfg=None, verbose=0):
    cfg = cfg or Config()
    keras.utils.set_random_seed(cfg.seed)

    classification.run(cfg, verbose=verbose)
    regression.run(cfg, verbose=verbose)

    print(f"\nPlots: {cfg.plot_dir}")


if __name__ == "__main__":
    main()