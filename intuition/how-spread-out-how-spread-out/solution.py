import math
def spread(values):
    # values: a list of numbers
    # return how spread out they are (0 if all the same)
    values.sort()
    mid = -1
    ans = 0
    if len(values) % 2 == 0:
        mid = (values[len(values) // 2 - 1] + values[len(values) // 2 ]) / 2
    else :
        mid = values[len(values) // 2]
    for i in range(len(values)):
        ans += (values[i] - mid) ** 2
    return math.sqrt(ans / len(values))