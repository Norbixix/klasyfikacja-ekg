from pathlib import Path

import numpy as np
import pandas as pd

KLASY = np.arange(5)


def wczytaj_ekg(plik):
    dane = pd.read_csv(plik, header=None, dtype=np.float32).to_numpy()
    if dane.shape[1] != 188 or not np.isfinite(dane).all():
        raise ValueError(f"{plik}: oczekiwano 187 próbek sygnału i etykiety, bez braków.")
    if not np.isin(dane[:, -1], KLASY).all():
        raise ValueError(f"{plik}: oczekiwano etykiet od 0 do 4.")
    return np.ascontiguousarray(dane[:, :-1, None]), dane[:, -1].astype(np.int32)


if __name__ == "__main__":
    katalog = Path.cwd()
    if not (katalog / "mitbih_train.csv").is_file():
        katalog = Path(__file__).resolve().parent / "data"
    X_train, y_train = wczytaj_ekg(katalog / "mitbih_train.csv")
    X_test, y_test = wczytaj_ekg(katalog / "mitbih_test.csv")
