import numpy as np
def classify(point, known_points, labels):
    # point: a new fruit, [size, redness]
    # known_points: fruits you already know, one [size, redness] each
    # labels: their names, e.g. "apple"
    # return the label of the known fruit it's most like
    curr_match_score = -999999
    curr_label = ""
    for i in range(len(known_points)):
        match_score = dot_product(point, known_points[i])
        if match_score > curr_match_score:
            curr_match_score = match_score
            curr_label = labels[i]
    return curr_label

def dot_product(point, known_point):
    return np.dot(np.array(point), np.array(known_point)) / (np.linalg.norm(np.array(point)) * np.linalg.norm(np.array(known_point)))
