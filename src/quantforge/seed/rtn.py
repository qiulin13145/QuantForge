"""Editable RTN start program for the independent single-lineage protocol."""

from _mxcore import mx
from _mxcore.layers import first_calls, forward, mods


def fit(x, w):
    _, codes, exponents = mx.encode(w)
    return codes, exponents, {}


def activate(x, state):
    _, codes, exponents = mx.encode(x)
    return x, codes, exponents


def quantize(model, windows, device, install):
    calls = first_calls(model.to(device), windows, device)
    model.cpu()
    for layer in model.model.layers:
        layer.to(device)
        _, inputs = forward(layer, calls, collect=True)
        for name, projection in mods(layer).items():
            x = inputs.pop(name).to(device)
            install(projection, x)
        calls, _ = forward(layer, calls)
        layer.cpu()
