"""un.py OUT CASE [options of join.py]: join.py with the scenes of mine.py: the solver before all repairs (arm tree), true error at every step against its own direct solve"""
import os, sys
import cases, mine
def _needs(): import join
mine.wrap(); cases.inside = lambda r: 0.; os.makedirs(sys.argv[1], exist_ok=True); s = open('join.py').read(); b = "\nif __name__ == '__main__':\n    main()\n"; assert s.count(b) == 1; exec(compile(s, 'join.py', 'exec'), dict(__name__='__main__'))
