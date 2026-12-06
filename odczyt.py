import numpy as np
import pandas as pd

KLASY = np.arange(5)


def wczytaj_ekg(plik):
    dane = pd.read_csv(plik, header=None, dtype=np.float32).to_numpy()
    if dane.shape[1] != 188 or not np.isfinite(dane).all():
        raise ValueError(f"{plik}: oczekiwano 187 próbek sygnału i etykiety, bez braków.")
    if not np.isin(dane[:, -1], KLASY).all():
        raise ValueError(f"{plik}: oczekiwano etykiet od 0 do 4.")
    # 187 próbek sygnału, potem etykieta klasy
    return np.ascontiguousarray(dane[:, :-1, None]), dane[:, -1].astype(np.int32)
