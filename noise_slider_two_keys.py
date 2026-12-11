"""
Same noisy messages, decoded with two keys, side by side.

Left:  the secret (good) basis.  Right: the public (bad) basis of the SAME lattice.
Each noisy message is joined by a line to the lattice point that rounding picks.
Green line = correct point, red line = wrong point. Drag the noise slider and
watch the public key fail long before the secret key does.

Run:     python noise_slider_two_keys.py
Output:  docs/noise_slider_two_keys.html  (self-contained, open in any browser)
Needs:   numpy, plotly
"""
import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

rng = np.random.default_rng(42)

# Secret basis: short, nearly orthogonal. Public basis: same lattice, skewed.
B_good = np.array([[10.0, 0.4, -0.3],
                   [-0.3, 10.0, 0.5],
                   [0.2, -0.4, 10.0]])
U = np.array([[1, 2, 3],
              [0, 1, 2],
              [0, 0, 1]], dtype=float)      # integer, det = 1 -> same lattice
assert round(np.linalg.det(U)) == 1
B_bad = B_good @ U

# Lattice points shown in both panels (they are the same set of points)
LIM = 28
g = np.arange(-6, 7)
pts = B_good @ np.array(np.meshgrid(g, g, g)).reshape(3, -1)
lattice = pts[:, np.all(np.abs(pts) <= LIM, axis=0)]

# Messages: points of a small 3x3x3 block, plus Gaussian noise of unit shape
N = 60
true_coords = rng.integers(-1, 2, size=(3, N))
true_pts = B_good @ true_coords
unit_noise = rng.normal(0, 1, size=(3, N))
noise_levels = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
STEP_MS = 1100   # how long each noise level stays on screen when you press Play


def babai_round(B, y):
    """Nearest-plane shortcut: write y in basis B, round the coefficients."""
    return B @ np.rint(np.linalg.solve(B, y))


def tethers(src, dst, mask):
    xs, ys, zs = [], [], []
    for i in np.nonzero(mask)[0]:
        xs += [src[0, i], dst[0, i], None]
        ys += [src[1, i], dst[1, i], None]
        zs += [src[2, i], dst[2, i], None]
    if not xs:                     # keep the trace (and its legend entry) even when empty
        xs, ys, zs = [None], [None], [None]
    return xs, ys, zs


def panel(B, received, show_legend):
    decoded = babai_round(B, received)
    ok = np.all(np.isclose(decoded, true_pts), axis=0)
    gx, gy, gz = tethers(received, decoded, ok)
    rx, ry, rz = tethers(received, decoded, ~ok)
    traces = [
        go.Scatter3d(x=lattice[0], y=lattice[1], z=lattice[2], mode="markers",
                     marker=dict(size=2.5, color="#7fdcff", opacity=0.35),
                     name="lattice points", showlegend=show_legend),
        go.Scatter3d(x=gx, y=gy, z=gz, mode="lines", line=dict(color="#2ecc71", width=4),
                     name="rounded to the RIGHT point", showlegend=show_legend),
        go.Scatter3d(x=rx, y=ry, z=rz, mode="lines", line=dict(color="#ff3b3b", width=4),
                     name="rounded to a WRONG point", showlegend=show_legend),
        go.Scatter3d(x=received[0], y=received[1], z=received[2], mode="markers",
                     marker=dict(size=2.5, color="white", symbol="diamond"),
                     name="received (noisy) message", showlegend=show_legend),
    ]
    return traces, ok.mean()


def build(sigma):
    received = true_pts + sigma * unit_noise
    left, acc_good = panel(B_good, received, True)
    right, acc_bad = panel(B_bad, received, False)
    return left + right, acc_good, acc_bad


def titles(acc_good, acc_bad, sigma):
    return (f"Noise σ = {sigma}:   secret key decodes {acc_good:.0%}   ·   "
            f"public key decodes {acc_bad:.0%}")


fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                    subplot_titles=("Secret key (short, square basis)",
                                    "Public key (long, skewed basis), same lattice"),
                    horizontal_spacing=0.02)
start = 0
traces, a_g, a_b = build(noise_levels[start])
for k, tr in enumerate(traces):
    fig.add_trace(tr, row=1, col=1 if k < 4 else 2)

frames = []
for s in noise_levels:
    tr, ag, ab = build(s)
    frames.append(go.Frame(data=tr, name=f"s{s}", layout=go.Layout(title_text=titles(ag, ab, s))))
fig.frames = frames

axis = dict(range=[-LIM, LIM], backgroundcolor="rgb(12,12,22)", gridcolor="rgb(40,45,70)", title="")
scene = dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="cube",
             camera=dict(eye=dict(x=1.25, y=1.25, z=0.8)))
fig.update_layout(
    title=titles(a_g, a_b, noise_levels[start]),
    template="plotly_dark", height=650,
    margin=dict(l=0, r=0, t=70, b=0),
    legend=dict(orientation="h", x=0.5, xanchor="center", y=0.12),
    scene=scene, scene2=scene,
    updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=0.06, xanchor="left", yanchor="top",
                      buttons=[dict(label="▶ Play", method="animate",
                                    args=[None, dict(frame=dict(duration=STEP_MS, redraw=True),
                                                     transition=dict(duration=0), fromcurrent=True)]),
                               dict(label="⏸ Pause", method="animate",
                                    args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
    sliders=[dict(active=start, x=0.2, y=0.06, len=0.75, pad=dict(t=30),
                  transition=dict(duration=0),
                  currentvalue=dict(prefix="Noise level σ = ", xanchor="right", font=dict(size=14)),
                  steps=[dict(method="animate", label=str(s),
                              args=[[f"s{s}"], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                         for s in noise_levels])],
)

for s in noise_levels:
    _, ag, ab = build(s)
    print(f"sigma={s}: secret {ag:.0%}  public {ab:.0%}")

os.makedirs("docs", exist_ok=True)
fig.write_html("docs/noise_slider_two_keys.html", include_plotlyjs="cdn")
print("Saved docs/noise_slider_two_keys.html")
fig.show()
