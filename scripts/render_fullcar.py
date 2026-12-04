#!/usr/bin/env python3
"""3D animation of the full-car run from the solver's nodal displacements (/ATH). Left doors and windscreen are drawn
see-through so the occupant and the airbag are visible."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thread as th
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
p = argparse.ArgumentParser(); p.add_argument("case_dir"); p.add_argument("--case", required=True); p.add_argument("--label", default="")
p.add_argument("--view", default="iso", choices=["iso", "side", "top", "structure"]); p.add_argument("--still", action="store_true"); p.add_argument("--field", default="parts", choices=["parts", "eps", "vm", "disp"]); p.add_argument("--vmax", type=float); p.add_argument("--azim", type=float); p.add_argument("--elev", type=float)
p.add_argument("--times", type=str, default="", help="comma-separated times (ms) for the stills, instead of start, middle and end")
p.add_argument("--notitle", action="store_true"); p.add_argument("--nocbar", action="store_true"); p.add_argument("--out", default=""); a = p.parse_args()
nodes, sh, sec, eids = {}, {}, None, {}
for line in open(os.path.join(a.case_dir, f"{a.case}_0000.rad")):
    if line.startswith("/"): sec = line.strip(); continue
    if line.startswith("#") or not line.strip(): continue
    if sec == "/NODE": nodes[int(line[:10])] = (float(line[10:30]), float(line[30:50]), float(line[50:70]))
    elif sec and sec.startswith("/SHELL/"):
        v = [int(line[k:k + 10]) for k in range(0, 50, 10)]; sh.setdefault(int(sec.split("/")[2]), []).append(v[1:]); eids.setdefault(int(sec.split("/")[2]), []).append(v[0])
N = len(nodes); X0 = np.array([nodes[k] for k in range(1, N + 1)])
t, blocks = th.time_series(os.path.join(a.case_dir, f"{a.case}T01a"))
frames = [np.asarray(b[-1]).reshape(-1, 3) for b in blocks]
DEF = [1, 2, 5, 6, 7]; field = {}
npz = os.path.join(a.case_dir, f"{a.case}_fields.npz")
if a.field == "disp":
    # total deformation as in a crash test: displacement of each node relative to the cabin, element mean
    info = json.load(open(os.path.join(a.case_dir, f"{a.case}_info.json"))); cm = int(info["cab_main"]) - 1
    for pp in DEF:
        if pp in sh:
            q = np.array(sh[pp]) - 1
            field[pp] = np.array([np.linalg.norm(fr[q] - fr[cm], axis=2).mean(axis=1) for fr in frames])
    vmax = a.vmax or max(float(v.max()) for v in field.values())
    cmap = plt.get_cmap("jet"); norm = matplotlib.colors.Normalize(0, vmax)
    cblabel = "Displacement relative to the cabin (mm)"
elif a.field != "parts" and not os.path.exists(os.path.join(a.case_dir, f"{a.case}T01b")) and os.path.exists(npz):
    Z = np.load(npz); pos = {int(e): i for i, e in enumerate(Z["eid"])}
    vals = Z["eps" if a.field == "eps" else "vm"].astype(float); nf = min(len(frames), len(vals)); frames, vals, t = frames[:nf], vals[:nf], t[:nf]
    for pp in DEF:
        if pp in eids: field[pp] = vals[:, [pos[e] for e in eids[pp]]]
    vmax = a.vmax or (0.3 if a.field == "eps" else 400.0)
    cmap = plt.get_cmap("jet"); norm = matplotlib.colors.Normalize(0, vmax)
    cblabel = "Effective plastic strain (max over thickness)" if a.field == "eps" else "Membrane von Mises stress (MPa)"
elif a.field != "parts":
    # element results written by the solver (/BTH/SHEL, PLAS + STRESS): F1 F2 F12 Q1 Q2 M1 M2 M12 EMIN EMAX, elements in id order
    tb, bb = th.time_series(os.path.join(a.case_dir, f"{a.case}T01b"))
    # the output order is the solver's internal order: read the element ids from the file header (group record: id, 3, 0, n, nvar, title)
    import struct; recs = list(th.records(os.path.join(a.case_dir, f"{a.case}T01b")))
    g = next(k for k, r in enumerate(recs) if len(r) == 60 and struct.unpack(">5i", r[:20])[1:3] == (3, 0) and struct.unpack(">5i", r[:20])[4] == 10)
    ng = struct.unpack(">5i", recs[g][:20])[3]; ids = [struct.unpack(">i", recs[g + 1 + i][:4])[0] for i in range(ng)]
    pos = {e: i for i, e in enumerate(ids)}
    vals = []
    for blk in bb:
        A = np.asarray(blk[-1]).reshape(-1, 10)
        vals.append(A[:, 9] if a.field == "eps" else np.sqrt(A[:, 0] ** 2 + A[:, 1] ** 2 - A[:, 0] * A[:, 1] + 3 * A[:, 2] ** 2))
    vals = np.array(vals); nf = min(len(frames), len(vals)); frames, vals, t = frames[:nf], vals[:nf], t[:nf]
    if a.field == "eps": vals = np.maximum.accumulate(vals, axis=0)   # plastic strain cannot decrease; guards against output noise
    for pp in DEF:
        if pp in eids: field[pp] = vals[:, [pos[e] for e in eids[pp]]]
    vmax = a.vmax or (0.3 if a.field == "eps" else 400.0)
    cmap = plt.get_cmap("jet"); norm = matplotlib.colors.Normalize(0, vmax)
    cblabel = "Effective plastic strain (max over thickness)" if a.field == "eps" else "Membrane von Mises stress (MPa)"
style = {1: ("#2a6fdb", 1.0), 2: ("#e08a1e", 1.0), 5: ("#555555", 1.0), 6: ("#8c564b", 1.0), 7: ("#c0392b", 1.0), 9: ("#b03a2e", 0.9),
         10: ("#b03a2e", 0.06), 11: ("#9ecae1", 0.12), 12: ("#222222", 1.0), 13: ("#f2b880", 1.0), 14: ("#f7f7f7", 0.9)}
order = [9, 10, 11, 12, 6, 5, 1, 2, 7, 13, 14] if a.view != "structure" else [5, 6, 1, 2]
fig = plt.figure(figsize=(10, 6), dpi=100); ax = fig.add_subplot(projection="3d")
def draw(k):
    ax.cla(); X = X0 + frames[k]
    for pp in order:
        if pp not in sh: continue
        q = np.array(sh[pp]) - 1; col, al = style[pp]
        if pp in field:
            pc = Poly3DCollection(X[q], facecolors=cmap(norm(field[pp][k])), edgecolor=(0, 0, 0, 0.15), linewidths=0.1)
        else:
            if field and pp in (9, 12): col, al = ("#9a9a9a", 0.9 if pp == 12 else 0.35)
            pc = Poly3DCollection(X[q], facecolor=col, edgecolor=(0, 0, 0, 0.08 if al > 0.5 else 0.0), linewidths=0.1, alpha=al)
        ax.add_collection3d(pc)
    yy, zz = (np.meshgrid([-700, 700], [250, 750]) if a.view == "structure" else np.meshgrid([-900, 900], [0, 1500])); ax.plot_surface(np.full_like(yy, 4.0), yy, zz, color="#777", alpha=0.35)
    if a.view == "structure":
        ax.set_xlim(-950, 100); ax.set_ylim(-700, 700); ax.set_zlim(250, 750); ax.set_box_aspect((1050, 1400, 500), zoom=1.3)
    else:
        ax.set_xlim(-3900, 300); ax.set_ylim(-1300, 1300); ax.set_zlim(-200, 1700); ax.set_box_aspect((4200, 2600, 1900), zoom=1.45)
    el, az = {"iso": (16, -60), "side": (3, 90), "top": (89, 90), "structure": (35, 60)}[a.view]; ax.view_init(a.elev if a.elev is not None else el, a.azim if a.azim is not None else az); ax.set_axis_off()
    ax.set_title(f"{a.label or a.case}   t = {t[k]:.0f} ms", fontsize=10)
draw_cb = lambda: field and fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.55, pad=0.0, label=cblabel)
sfx = "" if a.field == "parts" else "_" + a.field
if not a.nocbar: draw_cb()
if not a.still:
  anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
  anim.save(os.path.join(a.case_dir, f"{a.case}_{a.view}{sfx}.gif"), writer=PillowWriter(fps=8))
ks = [int(np.argmin(abs(np.asarray(t) - float(x)))) for x in a.times.split(",")] if a.times else (0, len(frames) // 2, len(frames) - 1)
odir = a.out or a.case_dir
for k in ks:
    draw(k)
    if a.notitle: ax.set_title("")
    fig.savefig(os.path.join(odir, f"{a.case}_{a.view}{sfx}_t{t[k]:03.0f}ms.png"), bbox_inches="tight", pad_inches=0.02)
