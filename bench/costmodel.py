#!/usr/bin/env python3
"""Cost model of a streamed sweep, built from component measurements and the solver's geometry; no constant is fitted to a
streamed run. Per rank and sweep (one trip of ts steps over a pencil of nz planes):
  kernels      sum over the block-steps of the planes each step computes x the in-HBM kernel time a plane-step at that width
  exchange     block-steps x the cost of an exchange call + planes exchanged x the cost a plane
  copies       the slab up to the GPU and back once a block, at the copy rate
  codec        GPU zfp: the stored fields coded and decoded once, at the coder's rate
  flash wait   sum over blocks of max(0, I/O - compute); serial I/O adds the I/O instead
  fill, drain  the first block's read and the last block's write, which nothing overlaps
Run: python3 bench/costmodel.py   (prints the model against the measured one-node runs)"""
import csv, math, os

# Components, each measured on its own on one MI300A node of LLNL Tuolumne, and a Rabbit of 16 NVMe drives.
COMP = dict(
    kern_us={64: 89.29, 128: 87.43, 256: 83.71, 512: 80.92, 1024: 79.29, 2048: 79.52},  # us a plane-step at 512^2 against planes in a launch
    exch_call=0.707e-3,                                         # s an exchange call
    exch_plane_n={1: 12.59e-6, 2: 21.16e-6, 4: 21.32e-6, 8: 31.57e-6},  # s a plane exchanged at 512^2, against nodes
    kern_width={337: 39.95 / 79.01, 512: 1.0, 673: 117.19 / 79.01},     # kernel time a plane at width a^2 over 512^2
    copy_bw=880e9,                                              # B/s host-device copies (blit kernels, SDMA off)
    zfp2d=(504.2e9, 491.7e9), zfp3d=(451.6e9, 433.3e9),         # B/s GPU zfp encode, decode (raw fp32 bytes, rate 8)
    zfp3d31=(690.3e9, 425.5e9), zfprd=(182.2e9, 413.0e9),       # run-at-a-time 3D encoder; rate-distortion allocation
    lossless=(9e6, 11e6),                                       # cells/s a thread, CPU fp16 lossless encode, decode
    S_read={1: 7.17e9, 2: 12.16e9, 4: 13.14e9, 8: 17.28e9, 12: 28.43e9, 16: 43.13e9},    # B/s one Rabbit, m nodes reading
    S_write={1: 7.25e9, 2: 9.40e9, 4: 22.01e9, 8: 36.66e9, 12: 45.88e9, 16: 50.85e9},   # writing
    S_mixed={1: 13.53e9, 2: 16.81e9, 4: 22.53e9, 8: 29.94e9, 12: 45.92e9, 16: 68.82e9}, # both at once
    in_hbm=0.3533e-9,                                           # s a cell-step in-core, 512^2 x 2048 a rank: the reference speed
)
# The acoustic wave equation (make wave): its own kernel and exchange components; the machine's stay.
WAVE_COMP = dict(
    kern_us={1024: 7.58, 2048: 7.62, 3072: 7.63, 4096: 7.61, 6144: 7.57},
    exch_call=0.28e-3,
    exch_plane_n={1: 1.89e-6, 2: 3.35e-6, 4: 3.75e-6, 8: 5.51e-6},
    kern_width={337: 4.42 / 7.44, 512: 1.0, 673: 14.65 / 7.44},
    in_hbm=0.0366e-9,
)
IGR_COMP = {k: COMP[k] for k in WAVE_COMP}
V = COMP.get

NV, NSTORE = 5, 6                                               # solved and stored fields (src/core.h)
WINDOW_REALS, DEVICE_REALS = 4 * NV + 3 + NV + 2, 3 * NV + 3    # reals a cell in the window and on the device (src/core.h)
NCPU_ONLINE = 192                                               # CPUs of a Tuolumne node
GROUPS = ("zfp3d", "zfp3d31", "zfprd")                          # codecs of 4-plane groups


def set_app(name):
    """switch between the IGR solver ("igr": R 12, nf 6) and the wave equation ("wave": R 4, nf 3)"""
    global NV, NSTORE, WINDOW_REALS, DEVICE_REALS
    NV, NSTORE = (2, 3) if name == "wave" else (5, 6)
    COMP.update(WAVE_COMP if name == "wave" else IGR_COMP)
    WINDOW_REALS, DEVICE_REALS = 4 * NV + 3 + NV + 2, 3 * NV + 3


def config_threads(nsets, ncpu=NCPU_ONLINE):
    return max(1, min(32, (ncpu // 4) // max(1, nsets)))


def geometry(nz, ts, hbm_mib, io_merge=1, R=12, nxi=512, nyi=512, skew=True, gpu=True, zfp3d=False, resident=0):
    """src/core.c grid_init: the window in planes from the HBM budget, then the block length tz, slab kp and block count"""
    per_cell = WINDOW_REALS + (DEVICE_REALS if gpu else 0)
    plane_bytes = (nxi + 2 * R) * (nyi + 2 * R) * per_cell * 4
    store_plane = nxi * nyi * NSTORE * 4
    slot = (store_plane + 4095) // 4096 * 4096
    nthr = config_threads(1) + 2 * config_threads(2)
    window = (hbm_mib * (1 << 20) - max(0, io_merge - 1) * slot * nthr - resident * store_plane) // plane_bytes
    halo = 2 * R * ts
    if skew:
        ext = (ts + 2) * R
        tz = window - ext - -(-((ts + 1) * 2 * R + ts * R) * NSTORE // per_cell)
        need = max(R * ts, 2 * R)
        if tz >= nz and window - halo < nz and (nz + 1) // 2 >= need: tz = (nz + 1) // 2
        if tz < nz:
            if zfp3d: tz = tz // 4 * 4
            if tz < need: return dict(ok=False, why=f"skewed window leaves {tz} planes < {need}")
            return dict(ok=True, skew=True, tz=tz, kp=tz + ext, nblk=-(-nz // tz))
    tz = min(window - halo, nz)
    if zfp3d and tz < nz: tz = tz // 4 * 4
    if tz < 1: return dict(ok=False, why="window holds no interior")
    return dict(ok=True, skew=False, tz=tz, kp=tz + halo, nblk=-(-nz // tz))


def skew_bands(nz, ts, tz, R=12):
    """planes computed and exchanged in one skewed sweep (src/pipeline.c solve_block_skew), and the width of each block-step"""
    nblk, lo, kp = -(-nz // tz), (ts + 1) * R, tz + (ts + 2) * R
    exchanged, widths = 0, []
    for b in range(nblk):
        nint = min(tz, nz - b * tz)
        for t in range(1, ts + 1):
            k0 = lo - (ts - t) * R if b == 0 else lo - t * R
            k1 = lo + nint if b == nblk - 1 else lo + nint - t * R
            exchanged += min(k1 + R, kp) - max(k0 - R, 0)
            widths.append(k1 - k0)
    return exchanged, widths


def overlap_bands(nz, ts, tz, R=12):
    """the same for overlapped tiling (src/pipeline.c solve_block; ts = 1 is the unblocked pipeline)"""
    exchanged, widths = 0, []
    for b in range(-(-nz // tz)):
        nint = min(tz, nz - b * tz); lo, np_ = R * ts, nint + 2 * R * ts
        for t in range(ts):
            k0, k1 = max(lo - (ts - 1 - t) * R, 0), min(lo + nint + (ts - 1 - t) * R, np_)
            exchanged += min(k1 + R, np_) - max(k0 - R, 0)
            widths.append(k1 - k0)
    return exchanged, widths


def interp(tab, x, log=False):
    """piecewise-linear (in log x if log) through the table, flat past its ends"""
    pts = sorted(tab.items())
    if x <= pts[0][0]: return pts[0][1]
    if x >= pts[-1][0]: return pts[-1][1]
    for (a, ya), (b, yb) in zip(pts, pts[1:]):
        if a <= x <= b:
            w = (math.log(x) - math.log(a)) / (math.log(b) - math.log(a)) if log else (x - a) / (b - a)
            return ya + w * (yb - ya)


def kern_us(planes): return interp(V("kern_us"), planes, log=True)


def kern_scale(nxi, nyi):
    """kernel time a plane at nxi x nyi over 512^2: linear in the width between measured widths, in the cells past them"""
    tab, a = V("kern_width"), math.sqrt(nxi * nyi)
    lo, hi = min(tab), max(tab)
    if a < lo: return tab[lo] * a * a / lo ** 2
    if a > hi: return tab[hi] * a * a / hi ** 2
    return interp(tab, a)


def sweep(nz, ts, hbm_mib=107520, io_merge=8, blocking="skew", codec="none", nf=6, io="overlapped", m=1, nodes=1, R=12,
          nxi=512, nyi=512, ranks=4, s_cap=None, resident=0):
    """seconds of one sweep a rank, by component. codec: none, zfp2d, zfp3d, zfp3d31, zfprd, lossless; blocking: skew or overlap;
    io: overlapped or serial; m: nodes streaming from the Rabbit; s_cap: the node's I/O limited to s_cap B/s; resident: planes
    held in HBM and never streamed"""
    geo = geometry(nz, ts, hbm_mib, io_merge, R, nxi, nyi, skew=blocking == "skew", zfp3d=codec in GROUPS, resident=resident)
    if not geo["ok"]: return dict(ok=False, why=geo["why"])
    tz, nblk, kp, skew = geo["tz"], geo["nblk"], geo["kp"], geo["skew"]
    cells_plane, pc = nxi * nyi, (nxi + 2 * R) * (nyi + 2 * R)
    exchanged, widths = (skew_bands if skew else overlap_bands)(nz, ts, tz, R)
    width_ok = 337 <= math.sqrt(nxi * nyi) <= 673
    o = dict(ok=True, tz=tz, nblk=nblk, skew=skew, extrapolated=[k for k, ok in
             (("kern_us", width_ok), ("exch_call", nodes <= 8), ("exch_plane", nodes <= 8 and width_ok)) if not ok])
    xp = V("exch_plane_n")[max(k for k in V("exch_plane_n") if k <= nodes)]
    o["kernels"] = sum(w * kern_us(w) for w in widths) * 1e-6 * kern_scale(nxi, nyi)
    o["exchange"] = nblk * ts * V("exch_call") + exchanged * xp * (nxi + nyi) / 1024
    o["copies"] = nblk * kp * pc * NSTORE * 4 * 2 / V("copy_bw")
    raw = nz * cells_plane * nf * 4
    o["codec"] = raw / V(codec)[0] + raw / V(codec)[1] if codec in ("zfp2d",) + GROUPS else 0.0
    plane_store = cells_plane * nf * (4 if codec == "none" else 1) * (nz - resident) / nz
    rd_b, wr_b = (tz if skew else kp) * plane_store * ranks, tz * plane_store * ranks   # a block's read and write, a node
    bw = lambda key: min(interp(V(key), m) / m, s_cap or math.inf)                     # a node's share of the Rabbit
    comp = o["kernels"] + o["exchange"] + o["copies"] + o["codec"]
    C_b = comp / nblk
    o["flash"] = o["flash_wait"] = o["fill_drain"] = 0.0
    if io == "serial":
        o["flash"] = nblk * (rd_b / bw("S_read") + wr_b / bw("S_write"))
    else:
        # read and write at once at the mixed rate until the smaller finishes, the rest of the larger alone
        lo_b, hi_b, alone = (wr_b, rd_b, bw("S_read")) if rd_b >= wr_b else (rd_b, wr_b, bw("S_write"))
        I_b = 2 * lo_b / bw("S_mixed") + (hi_b - lo_b) / alone
        if codec == "lossless":
            thr = config_threads(2)
            I_b = max(I_b, tz * cells_plane / (thr * V("lossless")[1]) + tz * cells_plane / (thr * V("lossless")[0]))
            o["flash_wait"] = max(0, nblk - 1) * max(0.0, I_b - C_b)
        elif nblk > 1:   # the first stage reads alone, the last writes alone, those between read and write at once
            o["flash_wait"] = (max(0.0, rd_b / bw("S_read") - C_b) + (nblk - 2) * max(0.0, I_b - C_b)
                               + max(0.0, wr_b / bw("S_write") - C_b))
        lh = ts * R * plane_store * ranks if skew else 0
        o["fill_drain"] = (rd_b + lh) / bw("S_read") + (wr_b + lh) / bw("S_write")
    o["total"] = comp + o["flash"] + o["flash_wait"] + o["fill_drain"]
    o["fraction"] = V("in_hbm") * cells_plane * nz * ts / o["total"]
    return o


# A whole run: capacity on the Rabbit, the trip depth with the shortest step, and flash wear.
XFS_NODE = 4096 * 2**30                       # Rabbit allocation limit a node
USABLE = 3942.5 / 4096                        # usable fraction of an xfs allocation
RABBIT_TOT = 24 * 2**40                       # flash of one Rabbit
SLOT_BPC = dict(none=24.0, zfp2d=6.0, zfp3d=6.0, zfp3d31=6.0, zfprd=6.0, lossless=6.03)   # stored bytes a cell
RABBIT_RATED_B, RATED_YEARS = 16 * 1.92e12, 5  # one drive-write a day of 16 drives, for 5 years
TS_CHOICES = (8, 12, 16, 24, 32, 48, 64)
_CAPS = None


def hbm_at_scale(n, q=0.5, full_gib=105.0):
    """the window (GiB) --hbm-auto leaves every rank of an n-node job with probability q: the minimum over 4n sockets drawn from
    844 measured ones (socket_free2m.csv), each capped as src/numamem.c caps it"""
    global _CAPS
    if _CAPS is None:
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "socket_free2m.csv")
        rows = list(csv.DictReader(l for l in open(f) if not l.startswith("#")))
        tot = WINDOW_REALS + DEVICE_REALS
        _CAPS = sorted(min(full_gib, float(r["free_gib"]) - 6, (float(r["free2m_gib"]) - 2) * tot / DEVICE_REALS) for r in rows)
    lev = 1 - (1 - q) ** (1.0 / (4 * n))
    return min(full_gib, _CAPS[min(len(_CAPS) - 1, max(0, int(lev * len(_CAPS))))])


def plan(cells, nodes, m, codec="none", hbm_gib=105.0, nxi=512, nyi=512, steps=1000):
    """the run the solver would make for `cells` on `nodes`, m to a Rabbit, 4 ranks a node: the trip depth with the shortest step,
    refused when the stored state exceeds the node's share of its Rabbit; wall time, node-hours, and the share of rated flash life"""
    nz = math.ceil(cells / (4 * nodes * nxi * nyi))
    if codec in GROUPS: nz = -(-nz // 4) * 4
    cap = min(XFS_NODE, RABBIT_TOT / m) * USABLE
    need = 4 * nxi * nyi * nz * SLOT_BPC[codec]
    base = dict(cells=cells, nodes=nodes, m=m, codec=codec, nz=nz, hbm_gib=hbm_gib)
    if need > cap: return dict(base, ok=False, why=f"capacity: {need / 2**40:.2f} TiB a node in slots, usable {cap / 2**40:.2f}")
    best = None
    for ts in TS_CHOICES:
        o = sweep(nz=nz, ts=ts, hbm_mib=int(hbm_gib * 1024), codec=codec, m=m, nodes=nodes, nxi=nxi, nyi=nyi)
        if o["ok"] and (best is None or o["total"] / ts < best["t"]): best = dict(o, ts=ts, t=o["total"] / ts)
    if best is None: return dict(base, ok=False, why="window: no trip depth fits")
    wall = best["t"] * steps
    written = cells * SLOT_BPC[codec] * steps / best["ts"]
    return dict(base, **best, wall_s=wall, node_hours=nodes * wall / 3600, bytes_written=written,
                life_frac=written / max(1, nodes // m) / (RABBIT_RATED_B * 365.25 * RATED_YEARS))


# Measured one-node runs: (label, sweep() configuration, measured s a sweep, and rank 0's step and exchange time where logged).
RUNS = [
    ("AB0 unblocked, serial I/O", dict(nz=34816, ts=1, blocking="overlap", io="serial"), dict(wall=247.84, step=2.8, exch=1.1)),
    ("AB1 unblocked, overlapped I/O", dict(nz=34816, ts=1, blocking="overlap"), dict(wall=144.02, step=2.9, exch=13.5)),
    ("AB2 overlapped tiling ts32", dict(nz=34816, ts=32, blocking="overlap"), dict(wall=222.40, step=119.4, exch=40.6)),
    ("AB3 skewed ts32", dict(nz=34816, ts=32), dict(wall=151.27, step=92.1, exch=16.7)),
    ("AB4 skewed ts64", dict(nz=34816, ts=64), dict(wall=229.53, step=185.7, exch=30.9)),
    ("AB5 + lossless (CPU)", dict(nz=34816, ts=64, codec="lossless"), dict(wall=245.54, step=193.1, exch=46.9)),
    ("AB6 + compressed (GPU)", dict(nz=34816, ts=64, codec="zfp3d"), dict(wall=224.28, step=188.3, exch=31.4)),
    ("EX9 ts48, 9x", dict(nz=57344, ts=48, io_merge=1, nf=5), dict(wall=275.88, step=228.0, exch=35.7)),
    ("EX9 ts64, 9x", dict(nz=57344, ts=64, io_merge=1, nf=5), dict(wall=366.67, step=305.9, exch=48.6)),
    ("21.8x skewed ts32", dict(nz=139264, ts=32, io_merge=1, nf=5), dict(wall=484.94, step=None, exch=None)),
    ("21.8x skewed ts48", dict(nz=139264, ts=48, io_merge=1, nf=5), dict(wall=645.02, step=None, exch=None)),
    ("21.8x skewed ts64", dict(nz=139264, ts=64, io_merge=1, nf=5), dict(wall=860.55, step=None, exch=None)),
    ("21.8x overlapped ts32", dict(nz=139264, ts=32, io_merge=1, nf=5, blocking="overlap"), dict(wall=713.70, step=None, exch=None)),
    ("10.9x skewed ts32", dict(nz=69632, ts=32, io_merge=1, nf=5), dict(wall=247.35, step=None, exch=None)),
    ("10.9x skewed ts48", dict(nz=69632, ts=48, io_merge=1, nf=5), dict(wall=328.49, step=None, exch=None)),
    ("10.9x skewed ts64", dict(nz=69632, ts=64, io_merge=1, nf=5), dict(wall=436.10, step=None, exch=None)),
    ("10.9x overlapped ts32", dict(nz=69632, ts=32, io_merge=1, nf=5, blocking="overlap"), dict(wall=360.69, step=None, exch=None)),
    ("30.8x lossless ts32", dict(nz=196608, ts=32, io_merge=1, nf=5, codec="lossless"), dict(wall=668.80, step=None, exch=None)),
    ("30.8x lossless ts64", dict(nz=196608, ts=64, io_merge=1, nf=5, codec="lossless"), dict(wall=1271.03, step=None, exch=None)),
    ("weak fp32, 1 node", dict(nz=17408, ts=64), dict(wall=121.61, step=None, exch=None)),
    ("weak compressed, 1 node", dict(nz=17408, ts=64, codec="zfprd"), dict(wall=115.39, step=None, exch=None)),
    ("fixed rate, 5.4x", dict(nz=34816, ts=64, codec="zfp3d31"), dict(wall=222.80, step=None, exch=None)),
    ("allocated, 5.4x", dict(nz=34816, ts=64, codec="zfprd"), dict(wall=223.30, step=None, exch=None)),
    ("allocated, 50x", dict(nz=319488, ts=64, codec="zfprd"), dict(wall=1995.60, step=None, exch=None)),
    ("allocated, 100x", dict(nz=638976, ts=64, codec="zfprd"), dict(wall=4021.48, step=None, exch=None)),
]


def main():
    f = lambda x: f"{x:6.1f}" if x is not None else "     -"
    print(f"{'run':32s} {'model':>8s} {'meas':>8s} {'err':>7s} | kernels   exch  copies  codec  flash  wait  fill/drain | meas step  exch")
    for lab, cfg, meas in RUNS:
        o = sweep(**cfg)
        if not o["ok"]: print(f"{lab:32s} refused: {o['why']}"); continue
        print(f"{lab:32s} {o['total']:8.1f} {meas['wall']:8.1f} {100 * (o['total'] / meas['wall'] - 1):+6.1f}% | "
              f"{o['kernels']:7.1f} {o['exchange']:6.1f} {o['copies']:7.1f} {o['codec']:6.1f} {o['flash']:6.1f} {o['flash_wait']:5.1f} {o['fill_drain']:10.1f} |"
              f" {f(meas['step'])} {f(meas['exch'])}" + (f"   extrapolated: {','.join(o['extrapolated'])}" if o["extrapolated"] else ""))


if __name__ == "__main__":
    main()
