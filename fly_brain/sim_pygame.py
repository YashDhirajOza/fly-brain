"""Real-time interactive optomotor circuit demo.

Left/Right arrow keys command a visual-world rotation stimulus. The stimulus
drives HS cells (mirrored left/right, since rotation produces opposite-direction
image motion in each eye). Signed connectome weights carry that through VS/HS
recurrent connections to the bilateral DNa02 steering descending neurons; the
DNa02 left/right activity difference is the turn command that rotates the fly.

Run with the Python 3.12 venv (pygame has no 3.14 wheel yet):
    ./.venv312/Scripts/python.exe -m fly_brain.sim_pygame
"""
import sys
import numpy as np
import pygame

from fly_brain.model import load_circuit, build_weight_matrix, LeakyRateNetwork

WIDTH, HEIGHT = 900, 500
TAU = 0.05
GAIN = 3.0
TURN_GAIN = 3.0
STIM_DECAY = 4.0  # 1/s, how fast stimulus relaxes to 0 with no key held


def main(test_frames: int | None = None):
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Fly optomotor circuit (real connectome)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)

    neurons, weights = load_circuit()
    w, _ = build_weight_matrix(neurons, weights)
    net = LeakyRateNetwork(w, tau=TAU, gain=GAIN)

    hs_r = ((neurons["type"].isin(["HSN", "HSE", "HSS"])) & (neurons["somaSide"] == "R")).to_numpy()
    hs_l = ((neurons["type"].isin(["HSN", "HSE", "HSS"])) & (neurons["somaSide"] == "L")).to_numpy()
    dn_r = ((neurons["type"] == "DNa02") & (neurons["somaSide"] == "R")).to_numpy()
    dn_l = ((neurons["type"] == "DNa02") & (neurons["somaSide"] == "L")).to_numpy()

    heading = 0.0
    stim = 0.0
    frame = 0
    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        dt = min(dt, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()
        target_stim = 0.0
        if keys[pygame.K_RIGHT]:
            target_stim = 1.0
        elif keys[pygame.K_LEFT]:
            target_stim = -1.0
        if keys[pygame.K_ESCAPE]:
            running = False
        stim += (target_stim - stim) * min(1.0, STIM_DECAY * dt)

        drive = np.zeros(net.n)
        drive[hs_r] = stim
        drive[hs_l] = -stim
        r = net.step(drive, dt)

        turn_command = r[dn_r].sum() - r[dn_l].sum()
        heading += TURN_GAIN * turn_command * dt

        draw(screen, font, heading, stim, r[hs_r].mean(), r[hs_l].mean(), r[dn_r].sum(), r[dn_l].sum())
        pygame.display.flip()

        frame += 1
        if test_frames is not None and frame >= test_frames:
            running = False

    pygame.quit()


def draw(screen, font, heading, stim, hs_r, hs_l, dn_r, dn_l):
    screen.fill((20, 20, 24))

    cx, cy = 230, 250
    length = 90
    tip = (cx + length * np.cos(heading), cy - length * np.sin(heading))
    tail = (cx - 0.4 * length * np.cos(heading), cy + 0.4 * length * np.sin(heading))
    pygame.draw.circle(screen, (60, 60, 70), (cx, cy), 130, 1)
    pygame.draw.line(screen, (240, 200, 60), tail, tip, 6)
    pygame.draw.circle(screen, (240, 200, 60), tip, 6)

    stim_label = "world -> LEFT" if stim < -0.1 else ("world -> RIGHT" if stim > 0.1 else "stationary")
    lines = [
        "Arrow keys: drive visual-world rotation stimulus. Esc: quit.",
        f"stimulus: {stim:+.2f}  ({stim_label})",
        f"HS activity   L={hs_l:+.2f}  R={hs_r:+.2f}",
        f"DNa02 activity L={dn_l:+.2f}  R={dn_r:+.2f}",
        f"heading: {np.degrees(heading) % 360:.1f} deg",
    ]
    for i, line in enumerate(lines):
        screen.blit(font.render(line, True, (220, 220, 220)), (480, 40 + 26 * i))

    bar_x = 480
    bar_y = 220
    bars = [("HS L", hs_l, (200, 120, 60)), ("HS R", hs_r, (200, 120, 60)),
            ("DNa02 L", dn_l / 2, (80, 160, 220)), ("DNa02 R", dn_r / 2, (80, 160, 220))]
    for i, (label, val, color) in enumerate(bars):
        y = bar_y + i * 40
        pygame.draw.line(screen, (80, 80, 80), (bar_x + 150, y), (bar_x + 150, y), 1)
        zero_x = bar_x + 150
        w = int(val * 120)
        rect = pygame.Rect(min(zero_x, zero_x + w), y, abs(w), 18)
        pygame.draw.rect(screen, color, rect)
        pygame.draw.line(screen, (150, 150, 150), (zero_x, y - 4), (zero_x, y + 22), 1)
        screen.blit(font.render(label, True, (200, 200, 200)), (bar_x, y))


if __name__ == "__main__":
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(test_frames=frames)
