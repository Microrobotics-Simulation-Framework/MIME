"""my reference: 80-bit solve; longer first panels if it is too large; the double solve beside it"""
import bie, bieq
def two(C, c):
    e = ''
    for f in (1., 1.5, 2.2):
        try: return bieq.two(C, c, fac=f)
        except ValueError as x: e = str(x)
    raise ValueError(e)
