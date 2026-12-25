"""run every case of sets.ARMS whose name starts with one of the given prefixes"""
import os, sys, time
import sf, sets

os.makedirs("out", exist_ok=True)
for name, args in sets.ARMS.items():
    if any(name.startswith(p) for p in sys.argv[1:]):
        t = time.time()
        print("==", name, args, flush=True)
        sf.main(args.split())
        print("   seconds %.1f" % (time.time() - t), flush=True)
