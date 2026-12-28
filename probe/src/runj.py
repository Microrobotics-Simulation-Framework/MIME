"""seats/r7m3d/pub/run.py with the fast solver: python runj.py "dict(solver='both',tol=1e-6)" SCENE OUT key=value ..  (their code untouched)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys

import join
import rule
opt = eval(sys.argv.pop(1), {})
rule.March = join.fit(rule.March)
for k, v in opt.items():
    assert hasattr(rule.March, k), k
    setattr(rule.March, k, v)
_step = rule.March.solve


def solve(self, new, A, B):
    X = _step(self, new, A, B)
    print("    solver: loads", B.shape[1], "took", self.info.get("took"), "each", self.info.get("steps"), "largest force error, load by load", ["%.0e" % v for v in self.info.get("off", [])],
          "make %.0f all %.0f" % (self.info.get("t_make", 0), self.info.get("t_solve", 0)), flush=True)
    return X


rule.March.solve = solve
import run
run.rule = rule
run.main()
