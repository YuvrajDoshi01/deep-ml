def encode(color, all_colors):
    # color: one of all_colors, e.g. "green"
    # all_colors: every color there is, e.g. ["red", "green", "blue"]
    # return a list of numbers for this color
    lst = []
    for i in range(len(all_colors)):
        if color == all_colors[i]:
            lst.append(1)
        else:
            lst.append(0)
    
    return lst

