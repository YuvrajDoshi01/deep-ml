import numpy as np
def together(xs, ys):
    # xs, ys: two lists of the same length, e.g. hours studied and test scores
    # return one number: how much they move together
    
    del_xs = []
    del_ys = []
    for i in range(1, len(xs)):
        del_xs.append(xs[i] - xs[i-1])
        del_ys.append(ys[i] - ys[i-1])
    return np.dot(np.array(del_xs), np.array(del_ys).T) / (np.linalg.norm(np.array(del_xs)) * np.linalg.norm(np.array(del_ys)))
