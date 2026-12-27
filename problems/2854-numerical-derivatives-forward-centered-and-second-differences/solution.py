import math


def first_derivative(f, x, dx, method="centered"):
    """Forward or centered difference estimate of f'(x), as an unrounded float."""
    if dx <= 0:
        raise ValueError("dx must be positive")
    if method == "forward":
        return float((f(x + dx) - f(x)) / dx)
    elif method == "centered":
        return float((f(x + dx) - f(x - dx)) / (2.0 * dx))
    else:
        raise ValueError("method must be 'forward' or 'centered'")


def second_derivative(f, x, dx, method="centered"):
    """Forward (two steps right) or centered estimate of f''(x), as an unrounded float."""
    if dx <= 0:
        raise ValueError("dx must be positive")
    if method == "forward":
        return float((f(x + 2.0 * dx) - 2.0 * f(x + dx) + f(x)) / (dx ** 2))
    elif method == "centered":
        return float((f(x + dx) - 2.0 * f(x) + f(x - dx)) / (dx ** 2))
    else:
        raise ValueError("method must be 'forward' or 'centered'")


def observed_order(f, x, exact, dx, method="centered", derivative=1):
    """log2 of the error ratio between steps dx and dx/2, rounded to 2 decimals; None if the method is exact."""
    if derivative == 1:
        est_fn = first_derivative
    elif derivative == 2:
        est_fn = second_derivative
    else:
        raise ValueError("derivative must be 1 or 2")

    e1 = abs(est_fn(f, x, dx, method=method) - exact)
    e2 = abs(est_fn(f, x, dx / 2.0, method=method) - exact)

    if e1 < 1e-9 or e2 < 1e-9:
        return None

    return round(math.log2(e1 / e2), 2)