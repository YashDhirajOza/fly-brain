# fly-brain: a real fly circuit steers a simulated fly

<p align="center"><img src="data/optomotor_response.gif" alt="Left: an arrow for the fly's heading turns while the world rotates. Right: activity of HS and VS cells over 8 seconds" width="760"></p>

When the world turns around a fruit fly, the fly turns with it. This reflex, the *optomotor response*, keeps its view steady. This project takes the part of the circuit behind it from the real wiring diagram of a fly brain, and lets that circuit steer a fly on screen.

## The circuit

27 neurons and 95 connections (412 synapses) from the [male CNS connectome](https://male-cns.janelia.org/) of Janelia FlyEM, version `male-cns:v0.9`.

| Neurons | Per side | Job |
|---|---|---|
| HS cells (HSN, HSE, HSS) | 3 | See sideways motion, so turning (yaw) |
| VS cells | 9 | See up and down motion, so roll and pitch |
| DNa02 | 1 | Carries the turn command out of the brain |

```mermaid
flowchart LR
    W["World rotates"] --> HS["HS cells"]
    HS <--> VS["VS cells"]
    HS -- "137 synapses" --> DN["DNa02<br/>left and right"]
    DN --> T["Fly turns"]
```

Each neuron is one number, its firing rate `r`:

```
dr/dt = (-r + tanh(gain * (W r + I))) / tau        tau = 50 ms, gain = 3
```

`W` holds the real synapse counts, scaled to 1. The sign of a connection comes from the predicted transmitter of the sending neuron. All 27 neurons here are predicted to use acetylcholine, so every connection in this small circuit is excitatory.

## What comes out

Rotate the world one way for 2 seconds and the right DNa02 ends up 2.0 units more active than the left. Rotate it the other way and the difference is -2.0. Without motion it stays at 0. The fly turns by that difference.

## Run it

```bash
pip install -r requirements.txt
python -m fly_brain.sim          # writes data/optomotor_response.gif in about 20 s
python -m fly_brain.sim_pygame   # turn the world yourself with the arrow keys
```

`sim_pygame` needs Python 3.12, because pygame has no wheel for 3.14 yet. The circuit is saved in `data/`, so you need no account. To download it again, get a free token at [neuprint.janelia.org](https://neuprint.janelia.org), set `NEUPRINT_TOKEN` and run `python -m fly_brain.fetch_circuit`.

| File | What it does |
|---|---|
| `fly_brain/fetch_circuit.py` | Downloads the neurons and their connections from neuPrint |
| `fly_brain/model.py` | Builds the signed weight matrix and the rate network |
| `fly_brain/sim.py` | Plays a fixed stimulus and saves the animation |
| `fly_brain/sim_pygame.py` | Live version for the keyboard |

## Limits

This is a toy. Real HS and VS cells have graded voltages, electrical synapses and input from thousands of neurons that are left out here. The transmitter signs are predictions, not measurements.

## Data and credit

Connectome data: Janelia FlyEM male CNS, licensed CC-BY. Paper: *Sexual dimorphism in the complete connectome of the Drosophila male central nervous system*, bioRxiv 2025, [doi:10.1101/2025.10.09.680999](https://doi.org/10.1101/2025.10.09.680999). DNa02 as a steering neuron: Rayshubskiy et al., 2020.

---

By [Yash Oza](https://yash-oza.vercel.app), data science student in Ahmedabad · [more projects](https://github.com/YashDhirajOza)
