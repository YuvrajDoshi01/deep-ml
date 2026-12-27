import numpy as np

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    # Your code here
    magnitude = np.linalg.norm(np.array(gradient, dtype = float))
    if magnitude == 0:
        return {
        'magnitude' : 0,
        'direction' : np.zeros(np.array(gradient).shape), 
        'descent_direction' : np.zeros(np.array(gradient).shape)
    }
    direction = np.array(gradient, dtype = float) / magnitude

    descent_direction = -1*direction
    return {
        'magnitude' : magnitude,
        'direction' : direction, 
        'descent_direction' : descent_direction
    }