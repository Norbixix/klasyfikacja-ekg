import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from odczyt import KLASY, wczytaj_ekg
from wyniki import PROJEKT, argumenty_danych, katalog_wynikow, metryki

NAZWY_KLAS = ("N", "S", "V", "F", "Q")


def ocen(args):
    x, y = wczytaj_ekg(args.dane / "mitbih_test.csv")
    model = tf.keras.models.load_model(args.model, compile=False)
    prawdopodobienstwa = model.predict(x, batch_size=128, verbose=0)
    # Klasa o największym prawdopodobieństwie
    pred = prawdopodobienstwa.argmax(axis=1)
    wyniki = metryki(y, pred)
    # Wiersze to klasy rzeczywiste, kolumny to przewidziane
    macierz = pd.DataFrame(
        confusion_matrix(y, pred, labels=KLASY), index=NAZWY_KLAS, columns=NAZWY_KLAS
    )
    precyzja, czulosc, f1, liczebnosc = precision_recall_fscore_support(
        y, pred, labels=KLASY, zero_division=0
    )
    klasy = pd.DataFrame({
        "klasa": NAZWY_KLAS, "precyzja": precyzja, "czulosc": czulosc,
        "f1": f1, "liczebnosc": liczebnosc,
    })
    katalog = katalog_wynikow(args.wyniki, "ocena_")
    pd.DataFrame([{"model": str(args.model), "liczebnosc": len(y), **wyniki}]).to_csv(
        katalog / "metryki.csv", index=False
    )
    klasy.to_csv(katalog / "metryki_klas.csv", index=False)
    macierz.to_csv(katalog / "macierz_pomylek.csv", index_label="klasa_rzeczywista")

    print("Przykładowe predykcje")
    for klasa in np.unique(y):
        indeks = np.flatnonzero(y == klasa)[0]
        wyniki_probki = ", ".join(
            f"{nazwa}: {p:.1%}" for nazwa, p in zip(NAZWY_KLAS, prawdopodobienstwa[indeks])
        )
        print(f"Wiersz {indeks + 1} | etykieta {NAZWY_KLAS[klasa]} | "
              f"predykcja {NAZWY_KLAS[pred[indeks]]} | {wyniki_probki}")

    print(f"\nWyniki testowe ({len(y)} przykładów)")
    print(f"Dokładność           {wyniki['accuracy']:.2%}")
    print(f"Średnia czułość klas {wyniki['balanced_accuracy']:.2%}")
    print(f"Macro-F1             {wyniki['macro_f1']:.4f}")
    print("\nMacierz pomyłek (wiersze: etykiety, kolumny: predykcje)")
    print(macierz.to_string())
    print(f"\nPliki oceny: {katalog}")


def argumenty_oceny(parser):
    parser.add_argument("--model", type=Path, default=PROJEKT / "najlepsze_parametry_cnn.keras")
    argumenty_danych(parser)


def main():
    parser = argparse.ArgumentParser(description="Ocena klasyfikatora EKG.")
    argumenty_oceny(parser)
    ocen(parser.parse_args())


if __name__ == "__main__":
    main()
