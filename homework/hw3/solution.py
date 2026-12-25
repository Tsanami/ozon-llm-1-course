import numpy as np


class SpeculativeSampler:
    def __init__(self, q: np.ndarray, p: np.ndarray) -> None:
        self.accept = np.divide(np.minimum(q, p), q, out=np.ones_like(q, dtype=float), where=q > 0)
        residual = np.maximum(p - q, 0)
        mass = residual.sum()
        self.residual = residual / mass if mass > 0 else None
        self.rng = np.random.default_rng()

    def accept_or_resample(self, sample: int) -> int:
        if self.residual is None or self.rng.random() < self.accept[sample]:
            return sample
        return int(self.rng.choice(self.residual.size, p=self.residual))


def update_memory(S: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    return S + np.outer(v - query(S, k), k)


def query(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    return S @ q

