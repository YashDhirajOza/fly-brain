"""Drive the HS/VS optomotor circuit with a synthetic visual-motion stimulus and
animate the resulting turning behavior (the fly's optomotor reflex).

HS cells encode yaw: strong evidence in the literature (e.g. Krapp & Hengstenberg,
Schnell et al.) that back-to-front horizontal motion on one eye drives HS cells to
turn the fly to follow the perceived rotation and stabilize its gaze.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from fly_brain.model import load_circuit, build_weight_matrix, LeakyRateNetwork

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DT = 0.01
T_END = 8.0
TAU = 0.05
GAIN = 3.0
TURN_GAIN = 2.5  # rad/s per unit mean HS activity


def stimulus(t: np.ndarray) -> np.ndarray:
    """Horizontal image-motion velocity seen by the eye: stationary, then a
    back-to-front sweep, then a front-to-back sweep, then stationary again."""
    s = np.zeros_like(t)
    s[(t >= 1.0) & (t < 3.0)] = 1.0
    s[(t >= 4.5) & (t < 6.5)] = -1.0
    return s


def run():
    neurons, weights = load_circuit()
    w, index = build_weight_matrix(neurons, weights)
    net = LeakyRateNetwork(w, tau=TAU, gain=GAIN)

    hs_mask = neurons["type"].isin(["HSN", "HSE", "HSS"]).to_numpy()
    vs_mask = neurons["type"].eq("VS").to_numpy()

    t = np.arange(0, T_END, DT)
    stim = stimulus(t)

    heading = 0.0
    headings = np.zeros_like(t)
    hs_trace = np.zeros_like(t)
    vs_trace = np.zeros_like(t)

    for i, ti in enumerate(t):
        drive = np.zeros(net.n)
        drive[hs_mask] = stim[i]
        r = net.step(drive, DT)
        turn_rate = TURN_GAIN * r[hs_mask].mean()
        heading += turn_rate * DT
        headings[i] = heading
        hs_trace[i] = r[hs_mask].mean()
        vs_trace[i] = r[vs_mask].mean()

    animate(t, stim, headings, hs_trace, vs_trace)


def animate(t, stim, headings, hs_trace, vs_trace):
    fig, (ax_fly, ax_trace) = plt.subplots(1, 2, figsize=(9, 4.5))

    ax_fly.set_xlim(-1.5, 1.5)
    ax_fly.set_ylim(-1.5, 1.5)
    ax_fly.set_aspect("equal")
    ax_fly.set_title("Fly heading (driven by HS/VS circuit)")
    ax_fly.axis("off")
    body, = ax_fly.plot([], [], "o-", color="black", lw=3, markersize=10)
    stim_text = ax_fly.text(-1.4, 1.3, "", fontsize=9)

    ax_trace.set_xlim(0, t[-1])
    ax_trace.set_ylim(-1.05, 1.05)
    ax_trace.set_title("Circuit activity (mean rate)")
    ax_trace.set_xlabel("time (s)")
    hs_line, = ax_trace.plot([], [], label="HS (yaw)", color="tab:orange")
    vs_line, = ax_trace.plot([], [], label="VS (roll/pitch)", color="tab:blue")
    ax_trace.legend(loc="upper right", fontsize=8)

    def init():
        body.set_data([], [])
        hs_line.set_data([], [])
        vs_line.set_data([], [])
        return body, hs_line, vs_line, stim_text

    def update(frame):
        h = headings[frame]
        x = [0, np.cos(h)]
        y = [0, np.sin(h)]
        body.set_data(x, y)

        s = stim[frame]
        label = "world rotating" if abs(s) > 1e-6 else "stationary"
        stim_text.set_text(f"t={t[frame]:.1f}s  stimulus: {label}")

        hs_line.set_data(t[:frame + 1], hs_trace[:frame + 1])
        vs_line.set_data(t[:frame + 1], vs_trace[:frame + 1])
        return body, hs_line, vs_line, stim_text

    step = 4  # thin frames for a reasonably sized gif
    frames = range(0, len(t), step)
    ani = animation.FuncAnimation(fig, update, frames=frames, init_func=init, blit=True)

    out_path = os.path.join(OUT_DIR, "optomotor_response.gif")
    ani.save(out_path, writer="pillow", fps=25)
    print(f"Saved animation -> {out_path}")


if __name__ == "__main__":
    run()
