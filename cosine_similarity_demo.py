## Cosine-similarity demo

import math


def cosine_similarity(a, b):

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(y * y for y in b))

    return dot_product / (magnitude_a * magnitude_b)


a = [1, 2, 3]
b = [2, 4, 6]
c = [3, 0, 0]

print(round(cosine_similarity(a, b), 4))
print(round(cosine_similarity(a, c), 4))
