"""run the cases of sets_ml.ARMS whose names start with the given prefixes"""
import os, sys, time
import sfml, sets_ml

os.makedirs("out", exist_ok=True)
for name, args in sets_ml.ARMS.items():
    if any(name.startswith(p) for p in sys.argv[1:]):
        t = time.time()
        print("==", name, args, flush=True)
        sfml.main(args.split() + ["--out", "out/%s.json" % name])
        print("   seconds %.1f" % (time.time() - t), flush=True)
