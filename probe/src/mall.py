"""all forms and time steps for one birth: args seed body which outdir forms dts [key=value ...]"""
import sys, subprocess, os
seed, b, w, od, forms, dts = sys.argv[1:7]
for f in forms.split(','):
    for d in dts.split(','):
        r = subprocess.run([sys.executable, '-B', 'mot.py', seed, b, w, f, d, '%s/m_%s_%s_%s_%s_%s.json' % (od, seed, b, w, f, d)] + sys.argv[7:])
        if r.returncode:
            sys.exit(r.returncode)
