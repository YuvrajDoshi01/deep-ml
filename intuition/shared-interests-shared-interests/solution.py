import numpy as np
def overlap(likes_a, likes_b):
    # likes_a, likes_b: what each person is into, e.g. ["chess", "jazz"]
    # return how much their interests overlap: 0 = nothing, 1 = identical
    a, b = set(likes_a), set(likes_b)
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)