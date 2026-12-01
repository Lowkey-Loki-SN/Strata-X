#!/usr/bin/env python3
"""moex/tools/dsv41/test_strong_profile.py - strong_profile.py on small made-up inputs (no engine, no GPU):
python3 moex/tools/dsv41/test_strong_profile.py"""
import os
import re
import subprocess
import sys
import tempfile
import unittest

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strong_profile.py")
BASE = """# strata-x expert profile: n_layer 3 n_expert 4, 8 experts, 2 decode routings this run, 2 in VRAM (layer expert count)
1 0 900.0
2 3 800.0
1 1 700.0
1 2 600.0
1 3 500.0
2 0 400.0
2 1 300.0
2 2 200.0
"""
#            layer expert chosen n03 n1 weight chunks c03 c1
TRACE_A = """# layer expert chosen lead>0.3 lead>1 weight chunks chunks_lead>0.3 chunks_lead>1 (0 of 40 leads below 0)
1 0 10 9 1 1.0 5 5 1
1 3 10 9 9 1.0 5 4 4
2 2 10 9 9 1.0 5 4 0
2 1 10 1 0 1.0 5 1 0
1 1 10 0 0 1.0 5 0 0
"""
TRACE_B = """# layer expert chosen lead>0.3 lead>1 weight chunks chunks_lead>0.3 chunks_lead>1
2 1 10 5 5 1.0 5 4 3
"""


def run(tmp, base, traces, *extra):
    bp = os.path.join(tmp, "base.txt")
    with open(bp, "w") as f:
        f.write(base)
    tps = []
    for i, t in enumerate(traces):
        tp = os.path.join(tmp, f"t{i}.txt")
        with open(tp, "w") as f:
            f.write(t)
        tps.append(tp)
    out = os.path.join(tmp, "out.txt")
    r = subprocess.run([sys.executable, TOOL, "--base", bp, "--out", out, *extra, *tps], capture_output=True, text=True)
    lines = open(out).read().splitlines() if r.returncode == 0 else []
    return r, lines


class StrongProfile(unittest.TestCase):
    def test_order_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, lines = run(tmp, BASE, [TRACE_A])
            self.assertEqual(r.returncode, 0, r.stderr)
            head, body = lines[0], [tuple(ln.split()) for ln in lines[1:]]
            keys = [(int(a), int(b)) for a, b, _ in body]
            # the VRAM tier as it is; then by chunks_lead>0.3 (4, 4, 1; the tie 1 3 / 2 2 in the base order); then the base order
            self.assertEqual(keys, [(1, 0), (2, 3), (1, 3), (2, 2), (2, 1), (1, 1), (1, 2), (2, 0)])
            counts = {(int(a), int(b)): c for a, b, c in body}
            self.assertEqual(counts[(1, 3)], "500.0")   # the base profile's count, not a made-up one
            self.assertEqual(counts[(2, 2)], "200.0")
            m = re.search(r"n_layer (\d+) n_expert (\d+), (\d+) experts, (\d+) in VRAM", head)
            self.assertEqual(m.groups(), ("3", "4", "8", "2"))

    def test_lead_1_and_two_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, lines = run(tmp, BASE, [TRACE_A, TRACE_B], "--lead", "1")
            self.assertEqual(r.returncode, 0, r.stderr)
            keys = [tuple(map(int, ln.split()[:2])) for ln in lines[1:]]
            # chunks_lead>1 summed: 1 3 -> 4, 2 1 -> 3 (trace B only); 1 0 is in VRAM; 2 2 has 0
            self.assertEqual(keys[2:4], [(1, 3), (2, 1)])
            self.assertEqual(len(keys), len(set(keys)), "an expert twice")

    def test_vram_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, lines = run(tmp, BASE, [TRACE_A], "--vram", "3")
            self.assertEqual(r.returncode, 0, r.stderr)
            keys = [tuple(map(int, ln.split()[:2])) for ln in lines[1:]]
            self.assertEqual(keys[:3], [(1, 0), (2, 3), (1, 1)])   # three in place, then the strong list
            self.assertEqual(keys[3:5], [(1, 3), (2, 2)])
            self.assertIn("3 in VRAM", lines[0])

    def test_strong_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, plain = run(tmp, BASE, [TRACE_A, TRACE_B])
            self.assertEqual(r.returncode, 0, r.stderr)
            r, lines = run(tmp, BASE, [TRACE_A, TRACE_B], "--strong-column")
            self.assertEqual(r.returncode, 0, r.stderr)
            # the same order and counts as without it, each line with the summed chunks_lead>0.3 as a 4th column
            self.assertEqual([" ".join(ln.split()[:3]) for ln in lines[1:]], plain[1:])
            score = {tuple(map(int, ln.split()[:2])): ln.split()[3] for ln in lines[1:]}
            self.assertEqual(score[(1, 0)], "5.00")   # a VRAM expert keeps its count too
            self.assertEqual(score[(2, 1)], "5.00")   # 1 + 4: summed over the traces
            self.assertEqual(score[(1, 1)], "0.00")
            self.assertTrue(all(len(ln.split()) == 4 for ln in lines[1:]))
            self.assertIn("the strong-need learner's score", lines[0])
            self.assertIn("a lead over 0.3 -", lines[0])   # (the engine reads the seed's margin from this)
            self.assertLess(lines[0].index("a lead over"), 1000)   # (the engine reads a header's first 1023 bytes)
            self.assertTrue(re.search(r"n_layer 3 n_expert 4, 8 experts, 2 in VRAM", lines[0]))

    def test_refuses_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, _ = run(tmp, BASE, ["1 0 10 9\n"])   # not a lead trace line
            self.assertNotEqual(r.returncode, 0)
            r, _ = run(tmp, BASE.replace(", 2 in VRAM", ""), [TRACE_A])   # no VRAM tier in the header
            self.assertNotEqual(r.returncode, 0)
            r, _ = run(tmp, BASE, [TRACE_A], "--vram", "9")   # more than the base profile's experts
            self.assertNotEqual(r.returncode, 0)
            r, _ = run(tmp, BASE, [TRACE_A], "--strong-column", "--lead", "1")   # the learner counts by 0.3's units
            self.assertNotEqual(r.returncode, 0)
            scored = "".join(ln if ln.startswith("#") or not ln.strip() else ln.rstrip("\n") + " 3.00\n" for ln in BASE.splitlines(True))
            for extra in (("--strong-column",), ()):   # a base with the learner's scores: refused, with the column or not
                r, _ = run(tmp, scored, [TRACE_A], *extra)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("learner's scores", r.stderr)


if __name__ == "__main__":
    unittest.main()
