import argparse
import csv
import json
from itertools import islice
from pathlib import Path

import numpy as np
from myhdl import StopSimulation, always, block, delay, instance

if __package__:
    from .conv1d import FILTERS, INPUT_SIZE, POSITIONS, conv1d_pool, ports
else:
    from conv1d import FILTERS, INPUT_SIZE, POSITIONS, conv1d_pool, ports


@block
def symulacja(probki, wagi, biasy, wynik):
    sygnaly = ports()
    # Wagi z JSON-a na wejściu bloku MyHDL
    filtr = conv1d_pool(**sygnaly, weights=wagi, biases=biasy)
    clock = sygnaly["clock"]

    @always(delay(1))
    def zegar():
        clock.next = not clock

    @instance
    def przebieg():
        sygnaly["reset"].next = True
        yield clock.negedge
        sygnaly["reset"].next = False
        # Podawanie próbek w takt zegara
        sygnaly["input_valid"].next = True
        for probka in probki:
            sygnaly["sample_in"].next = int(probka)
            yield clock.posedge
            while not sygnaly["input_ready"]:
                yield clock.posedge
            yield clock.negedge
        sygnaly["input_valid"].next = False

        # Odbiór wyników po max poolingu
        while not sygnaly["done"]:
            yield clock.negedge
            if sygnaly["output_valid"]:
                wynik.append(int(sygnaly["value_out"]))
        raise StopSimulation

    return filtr, zegar, przebieg


def main():
    katalog = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Symulacja Conv1D, ReLU i max poolingu w MyHDL.")
    parser.add_argument("--dane", type=Path, default=katalog.parent / "data" / "mitbih_test.csv")
    parser.add_argument("--wagi", type=Path, default=katalog / "wagi.json")
    parser.add_argument("--wiersz", type=int, default=1, help="Numer uderzenia w CSV, licząc od 1.")
    args = parser.parse_args()
    parametry = json.loads(args.wagi.read_text(encoding="utf-8"))
    # Po 7 kolejnych wag na filtr
    wagi = tuple(waga for filtr in parametry["weights"] for waga in filtr)
    biasy = tuple(parametry["biases"])

    # Jedno uderzenie z CSV
    with args.dane.open(encoding="utf-8-sig", newline="") as plik:
        wiersz = next(islice(csv.reader(plik), args.wiersz - 1, None))
    sygnal = np.asarray(wiersz[:INPUT_SIZE], dtype=float).reshape(INPUT_SIZE)

    # Kwantyzacja próbek do int8
    skala = parametry["input_scale"]
    probki = np.rint(sygnal / skala).clip(-128, 127).astype(np.int8)

    wynik = []
    symulacja(probki, wagi, biasy, wynik).run_sim()
    macierz = np.asarray(wynik).reshape(POSITIONS // 2, FILTERS)
    print(f"Uderzenie {args.wiersz} | pozycje: {len(macierz)} | filtry: {FILTERS}")
    print(macierz)


if __name__ == "__main__":
    main()
