"""run the cases of sets_t7.ARMS whose names start with the given prefixes"""
import os, sys, time
import sf, sfml, sets_t7

os.makedirs("out", exist_ok=True)
for name, (prog, args) in sets_t7.ARMS.items():
    if any(name.startswith(p) for p in sys.argv[1:]):
        t = time.time()
        print("==", name, prog, args, flush=True)
        (sf if prog == "sf" else sfml).main(args.split() + ["--out", "out/%s.json" % name])
        print("   seconds %.1f" % (time.time() - t), flush=True)
