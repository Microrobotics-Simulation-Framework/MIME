"""many.py "run.py arguments" "..." : several runs one after another in one process"""
import sys, run, traceback
for a in sys.argv[1:]:
    b = a.split()
    try: run.main(b[0], **dict(z.split('=') for z in b[1:]))
    except Exception: traceback.print_exc(); print('FAILED', a, flush=True)
