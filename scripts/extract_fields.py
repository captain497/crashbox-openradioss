#!/usr/bin/env python3
"""Save the shell result fields of a full-car run (gen_fullcar.py, /BTH/SHEL with PLAS + STRESS) in a compact npz,
so that plots of plastic strain and von Mises stress can be made after the large <case>T01b file is deleted.
Output <case>_fields.npz: t (ms), eid (element ids, solver output order), eps (effective plastic strain, max over
thickness, running max), vm (membrane von Mises stress, MPa); arrays [frame, element] in float16."""
import argparse, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thread as th
p = argparse.ArgumentParser(); p.add_argument("case_dir"); p.add_argument("--case", required=True); a = p.parse_args()
f = os.path.join(a.case_dir, f"{a.case}T01b")
t, bb = th.time_series(f)
recs = list(th.records(f))
g = next(k for k, r in enumerate(recs) if len(r) == 60 and struct.unpack(">5i", r[:20])[1:3] == (3, 0) and struct.unpack(">5i", r[:20])[4] == 10)
ng = struct.unpack(">5i", recs[g][:20])[3]; ids = np.array([struct.unpack(">i", recs[g + 1 + i][:4])[0] for i in range(ng)])
A = np.array([np.asarray(b[-1]).reshape(-1, 10) for b in bb])           # F1 F2 F12 Q1 Q2 M1 M2 M12 EMIN EMAX
vm = np.sqrt(A[:, :, 0] ** 2 + A[:, :, 1] ** 2 - A[:, :, 0] * A[:, :, 1] + 3 * A[:, :, 2] ** 2)
eps = np.maximum.accumulate(A[:, :, 9], axis=0)
np.savez_compressed(os.path.join(a.case_dir, f"{a.case}_fields.npz"), t=np.asarray(t, np.float32), eid=ids.astype(np.int32),
                    eps=eps.astype(np.float16), vm=vm.astype(np.float16))
print("fields", A.shape, "max eps", float(eps.max()), "max vm", float(vm.max()))
