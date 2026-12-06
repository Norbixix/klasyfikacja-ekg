import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np


def export(model, output):
    with ZipFile(model) as archive:
        layers = json.loads(archive.read("config.json"))["config"]["layers"]
        layer = next(item["config"] for item in layers if item["class_name"] == "Conv1D")
        if (layer["padding"], layer["strides"], layer["activation"]) != ("same", [2], "relu"):
            raise ValueError("Oczekiwano Conv1D z padding='same', stride=2 i ReLU.")
        with h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r") as weights:
            # Wagi i biasy pierwszej warstwy Conv1D
            first_conv = weights["layers/conv1d/vars"]
            kernel = first_conv["0"][:].astype(np.float64)
            bias = first_conv["1"][:].astype(np.float64)
    if kernel.shape != (7, 1, 16) or bias.shape != (16,):
        raise ValueError("Oczekiwano 16 filtrów długości 7 i jednego kanału wejściowego.")
    if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
        raise ValueError("Wagi i biasy muszą mieć skończone wartości.")

    # Skale kwantyzacji
    input_scale = 1 / 127
    weight_scale = float(np.max(np.abs(kernel))) / 127 or 1.0
    output_scale = input_scale * weight_scale
    # Jeden filtr na wiersz w JSON-ie
    weights_q = np.rint(kernel[:, 0, :].T / weight_scale).clip(-127, 127).astype(int)
    bias_q = np.rint(bias / output_scale)
    max_products = 7 * 128 * 127
    if np.any(np.abs(bias_q) > (2**31 - 1) - max_products):
        raise ValueError("Bias może przepełnić 32-bitowy akumulator.")

    data = {
        "model": Path(model).name,
        "input_scale": input_scale,
        "weight_scale": weight_scale,
        "output_scale": output_scale,
        "weights": weights_q.tolist(),
        "biases": bias_q.astype(int).tolist(),
    }
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eksport pierwszej Conv1D z modelu Keras.")
    parser.add_argument("model", type=Path, help="Plik .keras z projektu EKG")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("wagi.json"))
    args = parser.parse_args()
    export(args.model, args.output)
