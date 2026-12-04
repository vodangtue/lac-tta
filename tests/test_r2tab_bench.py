"""bench.py (audit round 2): the prepare(batch_size) hook runs right after construction, before the warm-up and before
every timed repeat, with the batch size of the stream.   python tests/test_r2tab_bench.py   (also under pytest; CPU)"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bench as BE  # noqa: E402


def test_prepare_before_timing():
    events, inst = [], [0]

    class Fake:
        def __init__(self):
            inst[0] += 1; self.i = inst[0]; self.ready = False; events.append(("init", self.i))

        def prepare(self, bs):
            events.append(("prepare", self.i, bs)); self.ready = True; return self

        def __call__(self, x):
            assert self.ready, "called before prepare()"
            events.append(("call", self.i)); return x.mean((2, 3))
    orig = BE.RUN.make_method
    BE.RUN.make_method = lambda spec, src, cstats, ctx=None, **kw: Fake()
    try:
        xs = [torch.rand(4, 3, 8, 8).half() for _ in range(3)]
        ms, spread, peak, persist, n_img = BE.bench(type("C", (), dict(src=None, cstats=None))(), "reservoirtta", xs)
    finally: BE.RUN.make_method = orig
    assert inst[0] == 1 + BE.REP, inst                                  # one warm-up instance + a fresh one per repeat
    for i in range(1, inst[0] + 1):
        ev = [e for e in events if e[1] == i]
        assert ev[0] == ("init", i) and ev[1] == ("prepare", i, 4), ev[:2]
    assert n_img == 4 * len(xs) and ms >= 0


if __name__ == "__main__":
    test_prepare_before_timing(); print("bench: prepare() before warm-up and timing ok")
