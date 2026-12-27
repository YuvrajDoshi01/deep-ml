import math
import numpy as np
PI = 3.14159

def power_grid_forecast(consumption_data):
    # 1) Subtract the daily fluctuation (10 * sin(2π * i / 10)) from each data point.
    # 2) Perform linear regression on the detrended data.
    # 3) Predict day 15's base consumption.
    # 4) Add the day 15 fluctuation back.
    # 5) Round, then add a 5% safety margin (rounded up).
    # 6) Return the final integer.
    detrended_data = []
    for i in range(len(consumption_data)):
        detrended_data.append(consumption_data[i] - 10*math.sin(2* PI * (i+1)/10))
    X = np.array(detrended_data)
    #  fit a linear regression model to 5 day ahead prediction? 10 -> 15th?
    x = np.arange(1, len(consumption_data) + 1, dtype=float)
    y = np.array(detrended_data, dtype=float)
    x = np.array(x, dtype = float)
    x = x.reshape(-1,1)
    y = np.array(y, dtype = float)
    y = y.reshape(-1,1)
    x = np.column_stack([np.ones(len(x)), x])  
    theta = np.linalg.inv(x.T @ x) @ x.T @ y

    y_pred = theta[1] * 15 + theta[0]   
    y_pred += 10*math.sin(2* PI * 15/10)
    y_pred = np.round(y_pred)
    y_pred *= 1.05
    y_pred = np.ceil(y_pred)
    return y_pred[0]