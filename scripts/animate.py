#!/usr/bin/env python3
"""Animation of the deforming tube from real solver output.

Nodal displacements DX DY DZ of every tube node are written by the solver to the
<case>T01a file (/ATH/NODE, every tend/40 ms). This script adds them to the initial
coordinates from the deck and renders the shell mesh frame by frame (GIF).
Colour = local fold depth proxy: radial inward/outward displacement of each node.

Both load cases are drawn the same way: tube base at the bottom, load coming from the top.
  * Standard (drop) model: base clamped, moving rigid wall comes down. Drawn as is.
  * Car-into-wall model (--car 1): the wall is FIXED at the top and the car pushes the tube base
    up into it. Drawn in a view that moves with the car (the base-ring displacement is subtracted
    from every node), so the base stays at the bottom and the wall comes down, exactly like the
    drop model. Shapes are unchanged; only the viewpoint moves.
crush = shortening of the tube = initial top height - current top height, measured from the base.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def read_deck(path):
    """Initial node coordinates, shell connectivity and the node ids listed under /ATH/NODE (deck order)."""
    nodes, shells, ath_ids, sec, in_ath = {}, [], [], None, False
    with open(path) as f:
        for line in f:
            if line.startswith("/"):
                sec = line.strip().split("/")[1]
                in_ath = line.startswith("/ATH/NODE")
                continue
            if line.startswith("#"):
                continue
            if sec == "NODE":
                nodes[int(line[:10])] = (float(line[10:30]), float(line[30:50]), float(line[50:70]))
            elif sec == "SHELL":
                v = [int(line[i:i + 10]) for i in range(0, 50, 10)]
                shells.append(v[1:5])
            if in_ath and line[:10].strip().isdigit():
                ath_ids.append(int(line[:10]))
    return nodes, shells, ath_ids


def is_car_model(case_dir, case, deck_path):
    info = os.path.join(case_dir, f"{case}_info.json")
    if os.path.exists(info):
        try:
            return int(json.load(open(info)).get("car", 0)) == 1
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    with open(deck_path) as f:
        return "FIXED_WALL" in f.read()


def car_view(X0, frames):
    """Move every frame into the view fixed to the car: subtract the mean z displacement of the
    base ring (the nodes at the lowest initial z, tied to the box mount)."""
    base = np.isclose(X0[:, 2], X0[:, 2].min(), atol=1e-6)
    out = []
    for X in frames:
        Y = X.copy()
        Y[:, 2] -= (X[base, 2] - X0[base, 2]).mean()
        out.append(Y)
    return out


def crush_of(X0, X):
    """Tube shortening measured from the base (mm)."""
    return X0[:, 2].max() - X[:, 2].max()


def main():
    import thread as th
    p = argparse.ArgumentParser()
    p.add_argument("case_dir"); p.add_argument("--case", default="BASE")
    p.add_argument("--out", default=None); p.add_argument("--fps", type=int, default=8)
    p.add_argument("--tmax", type=float, default=None, help="last time drawn (ms); default = all frames")
    a = p.parse_args()
    out = a.out or a.case_dir
    deck = os.path.join(a.case_dir, f"{a.case}_0000.rad")

    nodes, shells, ath_ids = read_deck(deck)
    if not ath_ids:
        ath_ids = sorted(i for i in nodes if i != max(nodes))
    idx = {nid: k for k, nid in enumerate(ath_ids)}
    X0 = np.array([nodes[i] for i in ath_ids])
    Q = np.array([[idx[n] for n in s] for s in shells])

    t, blocks = th.time_series(os.path.join(a.case_dir, f"{a.case}T01a"))
    t = np.asarray(t)
    frames = [X0 + np.asarray(b[-1]).reshape(-1, 3) for b in blocks]
    if a.tmax is not None:
        keep = [k for k in range(len(frames)) if t[k] <= a.tmax + 1e-9]
        frames, t = [frames[k] for k in keep], t[keep]
    car = is_car_model(a.case_dir, a.case, deck)
    if car:
        frames = car_view(X0, frames)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.animation import FuncAnimation, PillowWriter

    r0 = np.maximum(np.abs(X0[:, 0]), np.abs(X0[:, 1]))
    fig = plt.figure(figsize=(4.2, 5.6), dpi=110)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95)
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("coolwarm")

    def draw(k):
        ax.cla()
        X = frames[k]
        r = np.maximum(np.abs(X[:, 0]), np.abs(X[:, 1])) - r0
        c = cmap(np.clip(0.5 + r[Q].mean(axis=1) / 20.0, 0, 1))
        pc = Poly3DCollection(X[Q], facecolors=c, edgecolors=(0, 0, 0, 0.15), linewidths=0.1)
        ax.add_collection3d(pc)
        ax.set_xlim(-45, 45); ax.set_ylim(-45, 45); ax.set_zlim(0, 190)
        ax.set_box_aspect((90, 90, 190), zoom=1.1); ax.view_init(elev=12, azim=35)
        ax.set_axis_off()
        title = f"{a.case}  t = {t[k]:.1f} ms\ncrush = {crush_of(X0, X):.0f} mm"
        if car:
            title += "\ncar into fixed wall (view moves with car)"
        ax.set_title(title, fontsize=9)

    anim = FuncAnimation(fig, draw, frames=len(frames))
    anim.save(os.path.join(out, f"{a.case}_crush.gif"), writer=PillowWriter(fps=a.fps))
    # final deformed shape as a still
    draw(len(frames) - 1); fig.savefig(os.path.join(out, f"{a.case}_final_shape.png"), dpi=150)
    print(f"{len(frames)} frames, t = {t[0]:.2f} to {t[-1]:.2f} ms, car view = {car}")


if __name__ == "__main__":
    main()
