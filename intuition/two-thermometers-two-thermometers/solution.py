def best_guess(readings, wobbles):
    import math
    # readings: what each thermometer says, in degrees
    # wobbles: how much each one typically misses by
    # return one best estimate of the temperature
    sum_wobbles = 0
    for i in range(len(wobbles)):
        sum_wobbles += wobbles[i]
    weights = []
    total_weights = 0
    for i in range(len(wobbles)):
        weights.append(sum_wobbles / (wobbles[i])** 2)
        total_weights += weights[i]
    best_guess = 0
    for i in range(len(readings)):
        best_guess += readings[i] * weights[i]
    return best_guess / total_weights