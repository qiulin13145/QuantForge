"""Editable start program. All seven projections use bare GPTQ and nearest A4."""

import torch

from _mxcore import mx
from _mxcore.layers import first_calls, forward, mods


def fit(x, w):
    h = torch.zeros((x.size(1), x.size(1)), device=x.device)
    for chunk in x.split(8192):
        z = chunk.float()
        h.addmm_(z.T, z)
    h /= len(x)
    h.diagonal().add_(0.01 * h.diagonal().mean())
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    upper = torch.linalg.cholesky(inverse, upper=True)
    _, codes, exponents = mx.propagate(w, upper / upper.diagonal()[:, None])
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
