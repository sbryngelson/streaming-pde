#!/usr/bin/env python3
"""Full-machine projection from the cost model: the largest problem on all of Tuolumne and all of El Capitan, 16 nodes to a Rabbit,
4 ranks of 512^2 a node, skewed blocking at the trip depth with the shortest step; then one acoustic crossing of a 1e13-cell cube
on 256 nodes (4 to a Rabbit) and 1024 (16 to a Rabbit). The exchange was measured up to 8 nodes; larger runs use its 8-node cost.
Run: python3 bench/projection.py"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costmodel as cm

CFL = 0.3   # one crossing of N cells takes N / CFL steps


def largest(n, codec, m=16):
    """cells that fill every node's share of its Rabbit"""
    nz = int(min(cm.XFS_NODE, cm.RABBIT_TOT / m) * cm.USABLE / cm.SLOT_BPC[codec] // (4 * 512 * 512))
    return 4 * 512 * 512 * (nz - nz % 4) * n


def main():
    print("machine     storage    nodes  cells      ts   s/step  wear of 1000 steps  extrapolated")
    for mach, n in (("Tuolumne", 1136), ("El Capitan", 11264)):   # nodes in full 16-node chassis
        for codec in ("none", "zfprd"):
            cells = largest(n, codec)
            r = cm.plan(cells, n, 16, codec, hbm_gib=cm.hbm_at_scale(n))
            if not r["ok"]: print(f"{mach:11s} {codec:9s} {n:6d}  {cells:.2e}  {r['why']}"); continue
            print(f"{mach:11s} {codec:9s} {n:6d}  {cells:.2e} {r['ts']:4d} {r['t']:8.2f}  {100 * r['life_frac']:6.2f}%  {','.join(r['extrapolated'])}")
    cells = 1e13; L = cells ** (1 / 3); steps = round(L / CFL)
    print(f"\none crossing of a {cells:.0e}-cell cube: {steps} steps")
    for n, m in ((256, 4), (1024, 16)):
        px, py = 2 ** math.ceil(math.log2(4 * n) / 2), 2 ** math.floor(math.log2(4 * n) / 2)
        nxi, nyi = round(L / px), round(L / py)
        r = cm.plan(cells, n, m, "none", hbm_gib=cm.hbm_at_scale(n), nxi=nxi, nyi=nyi, steps=steps)
        if not r["ok"]: print(f"  {n} nodes, {m} a Rabbit: {r['why']}"); continue
        print(f"  {n} nodes, {m} a Rabbit: {nxi} x {nyi} a rank, ts {r['ts']}, {r['t']:.2f} s/step, {r['wall_s'] / 86400:.1f} days, "
              f"{r['node_hours']:.0f} node-hours, {100 * r['life_frac']:.1f}% of rated life ({','.join(r['extrapolated'])})")


if __name__ == "__main__":
    main()
