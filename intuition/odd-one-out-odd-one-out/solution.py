import numpy as np

def oddness(value, readings):
    # value: one reading to judge
    # readings: every sensor's reading, value included
    # return how unusual value is (0 = typical)
    avg_reading = 0
    sum_readings = 0
    cnt = 0
    for i in range(len(readings)):
        if value == readings[i]:
            cnt += 1
        else:
            sum_readings += readings[i]
    avg_reading = sum_readings / (len(readings) - cnt)
    sq_readings = 0
    for i in range(len(readings)):
        if value == readings[i]:
            cnt += 1
        else:
            sq_readings += (readings[i] - avg_reading) ** 2
    spread = (sq_readings / (len(readings) - cnt)) ** (1/2)

    z_scores = []
    ans = 0
    for i in range(len(readings)):
        z_scores.append((readings[i] - avg_reading) / spread)
        if value == readings[i]:
            ans = z_scores[i]
    return ans