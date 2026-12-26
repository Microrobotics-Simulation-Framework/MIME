"""test 1 with options: python run1.py key=val,... SCENE H [A]"""
import sys, vform
for z in sys.argv[1].split(','):
    if '=' in z: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
sys.argv = ['t1.py', 'V']+sys.argv[2:]; exec(compile(open('t1.py').read(), 't1.py', 'exec'))
