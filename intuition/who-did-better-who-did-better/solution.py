import math
def standout(score, class_scores):
    # score: one student's mark
    # class_scores: every mark in their class, theirs included
    # return how unusual it is: 0 = average, positive = above
    avg_score = 0
    max_score = 0
    for i in range(len(class_scores)):
        max_score = max(max_score , class_scores[i])
        avg_score += class_scores[i]
    avg_score = avg_score / len(class_scores)

    spread = 0
    score_sq = 0
    for i in range(len(class_scores)):
        score_sq += (class_scores[i] - avg_score) ** 2
    spread = math.sqrt(score_sq / len(class_scores))

    return ((score - avg_score) / max_score ) * (max_score / spread)
