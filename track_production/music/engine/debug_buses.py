"""Отладка баланса: RMS каждой шины по секциям ПОСЛЕ шинных гейнов (без мастеринга)."""
import sys
import numpy as np
from . import core as C, arrange as A, render as R

def main():
    buses = A.build_all()
    d, kt = R.stage_drums(buses, lambda m: None)
    b8, bs = R.stage_bass(buses, lambda m: None, kt)
    syn = R.stage_synths(buses, lambda m: None)
    G = R.BUS_GAINS
    table = {"drums": d * C.db(G["drums"]), "b808": b8 * C.db(G["b808"]), "bsaw": bs * C.db(G["bsaw"])}
    for k in ("lead", "pad", "choir", "fx", "atmo", "hall", "plate", "delay"):
        table[k] = syn[k] * C.db(G[k])
    secs = [("Intro",1,9),("V1",9,25),("PreH",25,29),("Hook1",29,37),("Break",37,41),("Stop",41,43),
            ("V2",43,75),("Hook2",75,83),("Bridge",83,91),("Hook3",91,104),("Outro",104,116)]
    print(f"{'bus':8s}" + "".join(f"{n:>7s}" for n,_,_ in secs) + "   | whole")
    tot = None
    for k, v in table.items():
        row = []
        for n, b0, b1 in secs:
            seg = v[C.pos(b0, 1):C.pos(b1, 1)]
            row.append(C.rms_db(seg))
        print(f"{k:8s}" + "".join(f"{r:7.1f}" for r in row) + f"   | {C.rms_db(v):6.1f} pk {C.peak_db(v):5.1f}")
        tot = v.copy() if tot is None else tot + v
    print(f"{'SUM':8s}" + "".join(f"{C.rms_db(tot[C.pos(b0,1):C.pos(b1,1)]):7.1f}" for _,b0,b1 in secs) + f"   | {C.rms_db(tot):6.1f} pk {C.peak_db(tot):5.1f}")

if __name__ == "__main__":
    main()
