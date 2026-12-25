"""run the cases of one group, one after another; a failing case does not stop the others"""
import os, sys, time, traceback
import vp3, sets

os.makedirs("out", exist_ok=True)
for name in sets.GROUPS[sys.argv[1]]:
    t = time.time()
    print("==", name, sets.CASES[name], flush=True)
    try:
        vp3.main(sets.CASES[name].split())
    except Exception:
        traceback.print_exc()
    print("   seconds %.1f" % (time.time() - t), flush=True)
