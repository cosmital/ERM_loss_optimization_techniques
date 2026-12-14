"""Original pixel task with disjoint calibration, target and assessment indices."""

import numpy as np

from experiments.mnist.mnist import images

SIZES = (512, 640, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288)
LAMBDAS = (0.10, 0.05)
REPETITIONS = tuple(range(1, 25))


def split(rep):
    pool = np.random.default_rng(753132).permutation(60000)[14336:]
    perm = np.random.default_rng([728043, rep]).permutation(pool)
    return perm[:640], perm[640:12928], perm[12928:]


def data(ids):
    pixels, digits = images("train")
    x = pixels[ids].astype(float)
    x *= 28 / np.linalg.norm(x, axis=1)[:, None]
    return x, np.where(digits[ids] >= 5, 1, -1)
