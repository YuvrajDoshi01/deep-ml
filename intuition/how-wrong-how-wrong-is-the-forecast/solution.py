def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    diff = []
    diffSum = 0
    for i in range(len(forecast)):
        diff.append(forecast[i] - actual[i])
        diffSum += (diff[i]) ** 2
    return ((diffSum)**1/2)/ len(forecast)
