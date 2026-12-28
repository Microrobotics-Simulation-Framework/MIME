from .field import Field
from .law import Law, Row
from .solve import Space
def solve(sc, h=1., off=(.37, .21), old=None, foot=None): return Space(sc, h, off, foot).solve(old)
