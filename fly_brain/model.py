"""Rate-based leaky neuron model wired by real connectome synapse weights and
neurotransmitter-sign predictions (male-cns:v0.9)."""
import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# Standard fast-transmitter sign convention in Drosophila connectome models
# (Ach/dopamine/serotonin/octopamine excitatory by default context here;
# GABA/glutamate inhibitory). Heuristic, not verified per-synapse.
NT_SIGN = {
    "acetylcholine": 1,
    "glutamate": -1,
    "gaba": -1,
    "histamine": -1,
    "dopamine": 1,
    "serotonin": 1,
    "octopamine": 1,
}


def load_circuit():
    neurons = pd.read_csv(os.path.join(DATA_DIR, "neurons.csv"))
    weights = pd.read_csv(os.path.join(DATA_DIR, "weights.csv"))
    return neurons, weights


def build_weight_matrix(neurons: pd.DataFrame, weights: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """N x N signed weight matrix: sign from the presynaptic neuron's predicted
    neurotransmitter, magnitude from normalized synapse count."""
    ids = neurons["bodyId"].tolist()
    index = {bid: i for i, bid in enumerate(ids)}
    nt_by_id = dict(zip(neurons["bodyId"], neurons["predictedNt"]))
    n = len(ids)
    w = np.zeros((n, n))
    for _, row in weights.iterrows():
        pre, post, wt = row["bodyId_pre"], row["bodyId_post"], row["weight"]
        if pre in index and post in index:
            sign = NT_SIGN.get(str(nt_by_id.get(pre)).lower(), 1)
            w[index[post], index[pre]] = sign * wt  # row=target, col=source

    max_abs = np.abs(w).max()
    if max_abs > 0:
        w = w / max_abs
    return w, index


class LeakyRateNetwork:
    """dr/dt = (-r + tanh(gain * (W @ r + I))) / tau"""

    def __init__(self, weight_matrix: np.ndarray, tau: float = 0.05, gain: float = 3.0):
        self.w = weight_matrix
        self.tau = tau
        self.gain = gain
        self.n = weight_matrix.shape[0]
        self.r = np.zeros(self.n)

    def reset(self):
        self.r = np.zeros(self.n)

    def step(self, input_drive: np.ndarray, dt: float) -> np.ndarray:
        total_drive = self.w @ self.r + input_drive
        target = np.tanh(self.gain * total_drive)
        self.r += dt * (-self.r + target) / self.tau
        return self.r
