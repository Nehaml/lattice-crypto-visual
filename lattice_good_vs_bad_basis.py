"""
Lattice cryptography in one picture: same lattice, good basis vs bad basis.

The secret key is a short, nearly orthogonal basis of a lattice. The public key
is a long, skewed basis of the SAME lattice (secret basis x unimodular matrix).
The lattice points never move; only the basis used to describe them changes.

A message is a lattice point plus small random noise. Decoding means finding
the nearest lattice point (Babai rounding: x = round(B^-1 * y)).
  - With the good (secret) basis, rounding almost always lands on the right point.
  - With the bad (public) basis, rounding often lands on the wrong one.
That gap is the trapdoor behind GGH-style lattice cryptography.

Run:  python lattice_good_vs_bad_basis.py
Output: docs/lattice_good_vs_bad_basis.html (interactive, open in any browser)
Needs: numpy, plotly
"""
import os
import numpy as np
import plotly.graph_objects as go

rng = np.random.default_rng(42)

# --- 1. Secret (good) basis: short, nearly orthogonal columns -------------
B_good = np.array([
    [10.0,  0.5, -0.3],
    [-0.4, 10.0,  0.6],
    [ 0.3, -0.5, 10.0],
])

# --- 2. Public (bad) basis = B_good @ U, U unimodular (integer, det = 1) ---
# U is built from integer column operations, so every intermediate basis
# describes exactly the same lattice.
steps = [(2, 1, 1), (2, 1, 1),            # b3 += b2  (twice)
         (2, 0, 1), (2, 0, 1), (2, 0, 1), # b3 += b1  (three times)
         (1, 0, 1), (1, 0, 1)]            # b2 += b1  (twice)
Us = [np.eye(3)]
for j, i, k in steps:
    U = Us[-1].copy()
    U[:, j] += k * U[:, i]
    Us.append(U)
U_final = Us[-1]
assert round(np.linalg.det(U_final)) == 1
B_bad = B_good @ U_final

# --- 3. The lattice itself: fixed points (independent of the basis) -------
g = np.arange(-6, 7)
coords = np.array(np.meshgrid(g, g, g)).reshape(3, -1)
pts = B_good @ coords
LIM = 40
inside = np.all(np.abs(pts) <= LIM, axis=0)
lattice = pts[:, inside]

# --- 4. Messages: lattice points + noise ----------------------------------
N, SIGMA = 80, 2.0
msg_coords = rng.integers(-2, 3, size=(3, N))
true_pts = B_good @ msg_coords
received = true_pts + rng.normal(0, SIGMA, size=(3, N))


def decode(B, y):
    """Babai rounding: express y in basis B, round coefficients."""
    return B @ np.rint(np.linalg.solve(B, y))


def parallelepiped(B):
    """12 edges of the fundamental cell spanned by the columns of B."""
    corners = {(a, b, c): B @ np.array([a, b, c]) for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    xs, ys, zs = [], [], []
    for (a, b, c), p in corners.items():
        for d in range(3):
            q = [a, b, c]
            if q[d] == 0:
                q[d] = 1
                r = corners[tuple(q)]
                xs += [p[0], r[0], None]
                ys += [p[1], r[1], None]
                zs += [p[2], r[2], None]
    return xs, ys, zs


def cell_mesh(B):
    """Translucent faces of the fundamental cell, so its shape is easy to see."""
    pts = np.array([B @ np.array([a, b, c]) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    # corner index = 4a + 2b + c; two triangles per face
    faces = [(0, 1, 3), (0, 3, 2), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 3, 7), (1, 7, 5)]
    i, j, k = zip(*faces)
    return go.Mesh3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], i=i, j=j, k=k,
                     color="#ffd166", opacity=0.18, name="cell", showlegend=False, hoverinfo="skip")


def frame_traces(B_draw, B_decode):
    decoded = decode(B_decode, received)
    ok = np.all(np.isclose(decoded, true_pts), axis=0)
    cx, cy, cz = parallelepiped(B_draw)
    traces = [
        go.Scatter3d(x=lattice[0], y=lattice[1], z=lattice[2], mode="markers",
                     marker=dict(size=2, color="#7fdcff", opacity=0.22), name="Lattice points (never move)"),
        cell_mesh(B_draw),
        go.Scatter3d(x=cx, y=cy, z=cz, mode="lines", line=dict(color="#ffd166", width=7),
                     name="Fundamental cell of the basis"),
    ]
    for k, col in enumerate(["#ff6b6b", "#06d6a0", "#a78bfa"]):
        v = B_draw[:, k]
        traces.append(go.Scatter3d(x=[0, v[0]], y=[0, v[1]], z=[0, v[2]], mode="lines",
                                   line=dict(color=col, width=16), name=f"basis vector b{k+1}"))
        traces.append(go.Scatter3d(x=[v[0]], y=[v[1]], z=[v[2]], mode="markers",
                                   marker=dict(size=7, color=col), showlegend=False, hoverinfo="skip"))
    traces += [
        go.Scatter3d(x=received[0, ok], y=received[1, ok], z=received[2, ok], mode="markers",
                     marker=dict(size=2.5, color="#2ecc71", symbol="diamond", opacity=0.8), name="decoded correctly"),
        go.Scatter3d(x=received[0, ~ok], y=received[1, ~ok], z=received[2, ~ok], mode="markers",
                     marker=dict(size=3, color="#ff3b3b", symbol="x", opacity=0.8), name="decoded WRONG"),
    ]
    return traces, ok.mean()


# --- 5. Frames: tween the basis between integer steps ---------------------
frames, labels = [], []
TWEEN = 10
for s in range(len(Us) - 1):
    for t in np.linspace(0, 1, TWEEN, endpoint=False):
        U_draw = (1 - t) * Us[s] + t * Us[s + 1]
        # only integer steps are true bases of the lattice: decode with the last one reached
        traces, acc = frame_traces(B_good @ U_draw, B_good @ Us[s])
        name = f"f{len(frames)}"
        frames.append(go.Frame(data=traces, name=name,
                               layout=go.Layout(title_text=f"Step {s}/{len(steps)} of the key scramble  ·  "
                                                           f"messages decoded correctly: {acc:.0%}")))
        labels.append(str(s) if t == 0 else "")
traces, acc = frame_traces(B_bad, B_bad)
frames.append(go.Frame(data=traces, name=f"f{len(frames)}",
                       layout=go.Layout(title_text=f"Public (bad) basis  ·  messages decoded correctly: {acc:.0%}")))
labels.append(str(len(steps)))

init, acc0 = frame_traces(B_good, B_good)
fig = go.Figure(data=init, frames=frames)
fig.update_layout(
    title=f"Secret (good) basis  ·  messages decoded correctly: {acc0:.0%}",
    template="plotly_dark",
    height=720,
    legend=dict(x=0.99, xanchor="right", y=0.9, bgcolor="rgba(0,0,0,0.5)"),
    margin=dict(l=0, r=0, t=80, b=0),
    scene=dict(
        xaxis=dict(range=[-LIM, LIM], title="x", backgroundcolor="rgb(12,12,22)"),
        yaxis=dict(range=[-LIM, LIM], title="y", backgroundcolor="rgb(12,12,22)"),
        zaxis=dict(range=[-LIM, LIM], title="z", backgroundcolor="rgb(12,12,22)"),
        aspectmode="cube",
        camera=dict(eye=dict(x=0.95, y=0.95, z=0.6)),
    ),
    annotations=[dict(text="Same lattice, two descriptions. Only the secret (good) basis decodes noisy messages reliably.",
                      x=0.5, y=1.0, xref="paper", yref="paper", showarrow=False, font=dict(size=13, color="#bbbbbb"))],
    updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=0.08, buttons=[
        dict(label="▶ Scramble key", method="animate",
             args=[None, dict(frame=dict(duration=120, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
        dict(label="⏸ Pause", method="animate",
             args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
    ])],
    sliders=[dict(active=0, x=0.2, y=0.08, len=0.75,
                  currentvalue=dict(prefix="Scramble step: "),
                  steps=[dict(method="animate", label=labels[k],
                              args=[[f"f{k}"], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                         for k in range(len(frames))])],
)

print(f"Good basis decodes {acc0:.0%} of noisy messages; bad basis decodes {frame_traces(B_bad, B_bad)[1]:.0%}.")

fig.show()  # displays inline in Colab / Jupyter
os.makedirs("docs", exist_ok=True)
fig.write_html("docs/lattice_good_vs_bad_basis.html", include_plotlyjs="cdn")  # self-contained: works offline, in previews and on GitHub Pages
print("Saved docs/lattice_good_vs_bad_basis.html")
