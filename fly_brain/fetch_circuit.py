"""Fetch the bilateral HS/VS -> DNa02 optomotor-steering circuit from male-cns:v0.9
and cache it locally.

HS (HSN/HSE/HSS) and VS lobula-plate tangential cells are motion-sensitive neurons
downstream of T4/T5; HS cells encode yaw rotation. DNa02 is a steering descending
neuron (Rayshubskiy et al. 2020) that receives direct, ipsilateral synaptic input
from HS cells and carries the turn command out of the brain toward flight/walking
motor circuits. male-cns:v0.9 includes both hemispheres and per-neuron predicted
neurotransmitter, so signed (excitatory/inhibitory) weights are now possible.
"""
import os
import pandas as pd
from neuprint import fetch_neurons, fetch_adjacencies, NeuronCriteria as NC

from fly_brain.neuprint_client import get_client

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
NEURON_TYPES = ["HSN", "HSE", "HSS", "VS", "DNa02"]


def fetch_and_cache():
    client = get_client()
    neuron_df, _ = fetch_neurons(NC(type=NEURON_TYPES), client=client)
    ids = neuron_df["bodyId"].tolist()

    _, conn_df = fetch_adjacencies(sources=NC(bodyId=ids), targets=NC(bodyId=ids), client=client)
    weights = conn_df.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()

    os.makedirs(DATA_DIR, exist_ok=True)
    neuron_path = os.path.join(DATA_DIR, "neurons.csv")
    weight_path = os.path.join(DATA_DIR, "weights.csv")
    cols = ["bodyId", "type", "instance", "somaSide", "predictedNt", "pre", "post"]
    neuron_df[cols].to_csv(neuron_path, index=False)
    weights.to_csv(weight_path, index=False)
    print(f"Cached {len(neuron_df)} neurons -> {neuron_path}")
    print(f"Cached {len(weights)} weighted edges -> {weight_path}")
    return neuron_df, weights


if __name__ == "__main__":
    fetch_and_cache()
