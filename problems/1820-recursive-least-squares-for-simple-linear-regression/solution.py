import numpy as np

def online_simple_regression(xs, ys):
    # return (N, 2) array of (w0, w1) after each point
    n = 0
    mean_x = 0.0
    mean_y = 0.0
    M2_x = 0.0
    C_xy = 0.0
    results = []

    for x, y in zip(xs, ys):
        x = float(x)
        y = float(y)
        n += 1

        dx = x - mean_x
        mean_x += dx / n
        dy = y - mean_y
        mean_y += dy / n

        M2_x += dx * (x - mean_x)
        C_xy += dx * (y - mean_y)

        if M2_x == 0.0:
            w1 = 0.0
            w0 = mean_y
        else:
            w1 = C_xy / M2_x
            w0 = mean_y - w1 * mean_x

        results.append([w0, w1])

    return np.array(results, dtype=float)
