"""march with points by the rule: python carry3.py EPS  <arguments of carry.py>   (level boxes)"""
import sys, carry, pts3, scenes  # sent along
eps = float(sys.argv.pop(1)); carry.March = lambda *a, tensor=0, inward=0, **k: pts3.March(*a, eps=eps, end=True, **k)
if __name__ == '__main__': carry.main()
