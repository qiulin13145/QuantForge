def reconstruct(x, w):
    h = gram(x)
    h = h + 0.01 * mean(diag(h)) * eye(h)
    upper = inverse_factor(h)
    return propagate(w, upper)


def activate(x, state):
    return nearest(x)
