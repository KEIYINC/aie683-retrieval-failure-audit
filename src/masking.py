import numpy as np


def mask_qrels(qrels, retention, seed):
    if not 0 <= retention <= 1:
        raise ValueError("Retention outside [0,1]")
    rng = np.random.default_rng(seed)
    # Draw a uniform for every original pair, even if an earlier pair is hidden.
    # Repeating the seed therefore nests all retention conditions.
    return {q: {d: qrels[q][d] for d in sorted(qrels[q]) if rng.random() < retention}
            for q in sorted(qrels)}
