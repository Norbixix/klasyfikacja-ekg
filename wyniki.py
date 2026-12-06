import tempfile
from argparse import ArgumentTypeError
from pathlib import Path

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from odczyt import KLASY

PROJEKT = Path(__file__).resolve().parent


def metryki(y, pred):
    # Trzy metryki do porównania modeli
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=KLASY, average="macro", zero_division=0),
    }


def katalog_wynikow(sciezka, przedrostek):
    if sciezka is not None:
        sciezka.mkdir(parents=True)
        return sciezka
    glowny = PROJEKT / "runs"
    glowny.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=przedrostek, dir=glowny))


def argumenty_danych(parser):
    parser.add_argument("--dane", type=Path, default=PROJEKT / "data")
    parser.add_argument("--wyniki", type=nowy_katalog, help="Nowy katalog wyników (domyślnie w runs/).")


def nowy_katalog(wartosc):
    sciezka = Path(wartosc)
    if sciezka.exists():
        raise ArgumentTypeError("--wyniki musi wskazywać nowy katalog.")
    return sciezka
