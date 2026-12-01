import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from odczyt import KLASY, wczytaj_ekg

PROJEKT = Path(__file__).resolve().parent
NAZWY_KLAS = ("N", "S", "V", "F", "Q")
METRYKI = ["accuracy", "balanced_accuracy", "macro_f1"]
PARAMETRY = ["batch", "wykladnik_wag", "limit_epok"]


def zbuduj_model():
    return tf.keras.Sequential([
        tf.keras.Input(shape=(187, 1)),
        tf.keras.layers.Conv1D(16, 7, strides=2, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(32, 5, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(len(KLASY), activation="softmax"),
    ])


def metryki(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=KLASY, average="macro", zero_division=0),
    }


class ZapisWalidacji(tf.keras.callbacks.Callback):
    def __init__(self, walidacja, batch, limity, katalog):
        super().__init__()
        self.x, self.y = walidacja
        self.batch = batch
        self.limity = limity
        self.katalog = katalog
        self.najlepszy = None
        self.wyniki = []

    def on_epoch_end(self, epoch, logs=None):
        epoka = epoch + 1
        pred = self.model.predict(self.x, batch_size=self.batch, verbose=0).argmax(axis=1)
        wyniki = metryki(self.y, pred)
        wynik = float(np.mean(list(wyniki.values())))
        if logs is not None:
            logs.update({f"val_{nazwa}": wartosc for nazwa, wartosc in wyniki.items()})
            logs["val_wynik"] = wynik
        plik = self.katalog / "najlepsza_epoka.keras"
        if self.najlepszy is None or wynik > self.najlepszy["wynik"]:
            self.model.save(plik)
            self.najlepszy = {"epoka": epoka, "wynik": wynik, **wyniki}
        if epoka in self.limity:
            shutil.copyfile(plik, self.katalog / f"limit_{epoka}.keras")
            self.wyniki.append({"limit_epok": epoka, **self.najlepszy})


def ucz_wariant(trening, walidacja, ziarno, batch, limity, wagi_klas, katalog):
    x, y = trening
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(ziarno)
    model = zbuduj_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    partie = (
        tf.data.Dataset.from_tensor_slices((x, y))
        .shuffle(len(y), seed=ziarno, reshuffle_each_iteration=True)
        .batch(batch)
        .prefetch(1)
    )
    zapis = ZapisWalidacji(walidacja, batch, limity, katalog)
    historia = model.fit(
        partie,
        epochs=limity[-1],
        shuffle=False,
        class_weight=dict(zip(KLASY.tolist(), wagi_klas.tolist())),
        callbacks=[zapis],
        verbose=2,
    )
    pd.DataFrame(historia.history, index=pd.RangeIndex(1, limity[-1] + 1, name="epoka")).to_csv(
        katalog / "historia.csv"
    )
    return zapis.wyniki


def katalog_wynikow(sciezka, przedrostek):
    if sciezka is not None:
        sciezka.mkdir(parents=True)
        return sciezka
    glowny = PROJEKT / "runs"
    glowny.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=przedrostek, dir=glowny))


def ucz(args):
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    x, y = wczytaj_ekg(args.dane / "mitbih_train.csv")
    x_tr, x_val, y_tr, y_val = train_test_split(
        x, y, test_size=0.15, random_state=42, stratify=y
    )
    wagi_pelne = compute_class_weight("balanced", classes=KLASY, y=y_tr)
    katalog = katalog_wynikow(args.wyniki, "trening_")
    print(f"Wyniki treningu: {katalog}", flush=True)

    proby = []
    for ziarno in args.ziarna:
        for batch in args.batche:
            for wykladnik in args.wykladniki:
                wagi = wagi_pelne ** wykladnik
                wagi /= np.mean(wagi[y_tr])
                podkatalog = katalog / f"ziarno_{ziarno}_batch_{batch}_wagi_{wykladnik}"
                podkatalog.mkdir()
                print(f"Ziarno {ziarno}, batch {batch}, wykładnik wag {wykladnik}", flush=True)
                wyniki = ucz_wariant(
                    (x_tr, y_tr), (x_val, y_val), ziarno, batch, args.epoki, wagi, podkatalog
                )
                for wynik in wyniki:
                    zapis = podkatalog / f"limit_{wynik['limit_epok']}.keras"
                    proby.append({
                        "ziarno": ziarno, "batch": batch, "wykladnik_wag": wykladnik,
                        **wynik, "checkpoint": zapis.relative_to(katalog).as_posix(),
                    })
                pd.DataFrame(proby).to_csv(katalog / "proby.csv", index=False)

    tabela = pd.DataFrame(proby)
    grupy = tabela.groupby(PARAMETRY)
    ranking = (
        grupy[["wynik", *METRYKI]].mean()
        .join(grupy["wynik"].std().rename("wynik_odchylenie"))
        .reset_index()
        .sort_values(["wynik", *PARAMETRY], ascending=[False, True, True, True])
    )
    ranking.to_csv(katalog / "ranking.csv", index=False)
    pierwsza = ranking.iloc[0]
    konfiguracja = tabela.loc[tabela[PARAMETRY].eq(pierwsza[PARAMETRY]).all(axis=1)]
    wybrany = konfiguracja.sort_values(["wynik", "ziarno"], ascending=[False, True]).iloc[0]
    shutil.copyfile(katalog / wybrany["checkpoint"], katalog / "najlepszy.keras")
    opis = wybrany.to_dict()
    opis["wynik_sredni_konfiguracji"] = float(pierwsza["wynik"])
    opis["ziarno_podzialu_danych"] = 42
    (katalog / "konfiguracja.json").write_text(
        json.dumps(opis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(ranking.head(10).to_string(index=False))
    print(f"Wybrany model: {katalog / 'najlepszy.keras'}")


def ocen(args):
    x, y = wczytaj_ekg(args.dane / "mitbih_test.csv")
    model = tf.keras.models.load_model(args.model, compile=False)
    prawdopodobienstwa = model.predict(x, batch_size=128, verbose=0)
    pred = prawdopodobienstwa.argmax(axis=1)
    wyniki = metryki(y, pred)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Trening, strojenie i ocena sieci 1D CNN dla EKG.")
    tryby = parser.add_subparsers(dest="tryb", required=True)
    trening = tryby.add_parser("ucz", help="Porównaj konfiguracje na walidacji.")
    trening.add_argument("--ziarna", nargs="+", type=int, default=[42, 63, 123])
    trening.add_argument("--batche", nargs="+", type=int, default=[128, 256, 512])
    trening.add_argument("--epoki", nargs="+", type=int, default=[10, 20, 30])
    trening.add_argument("--wykladniki", nargs="+", type=float, default=[0, 0.25, 0.5])

    ocena = tryby.add_parser("ocen", help="Oceń zapisany model na zbiorze testowym.")
    ocena.add_argument("--model", type=Path, default=PROJEKT / "najlepsze_parametry_cnn.keras")
    for tryb in (trening, ocena):
        tryb.add_argument("--dane", type=Path, default=PROJEKT / "data")
        tryb.add_argument("--wyniki", type=Path, help="Nowy katalog wyników (domyślnie w runs/).")

    args = parser.parse_args(argv)
    if args.wyniki is not None and args.wyniki.exists():
        parser.error("--wyniki musi wskazywać nowy katalog.")
    if args.tryb == "ocen":
        ocen(args)
        return

    if min(args.batche) < 1 or min(args.epoki) < 1:
        parser.error("Rozmiary partii i limity epok muszą być dodatnie.")
    if any(not 0 <= w <= 1 for w in args.wykladniki):
        parser.error("Wykładniki wag muszą być w zakresie 0–1.")
    if any(not 0 <= z < 2**32 for z in args.ziarna):
        parser.error("Ziarna muszą być liczbami nieujemnymi mniejszymi od 2^32.")
    args.ziarna = sorted(set(args.ziarna))
    args.batche = sorted(set(args.batche))
    args.epoki = sorted(set(args.epoki))
    args.wykladniki = sorted(set(args.wykladniki))
    ucz(args)


if __name__ == "__main__":
    main()
