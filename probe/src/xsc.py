"""extremes outside the test set: very thin sheets, strongly shear-thinning fluid, a body between two others"""
from mscene import *
def get(n):
    P = [dict(side=11, p=30.)]
    return {'X_v_p01': lambda: scene(n, PLAIN, [(bar(3, 2, 1.8, .01), mat(100.))]), 'X_v_p01_gap': lambda: scene(n, PLAIN, [(bar(3, .035, 1.8, .01), mat(100.))]), 'X_c_p01': lambda: scene(n, PLAIN, [(bar(3, 2, 1.8, .01), mat(1., lam=3.))], [1]),
        'X_c_p01_stiff': lambda: scene(n, PLAIN, [(bar(3, 2, 1.8, .01), mat(100., lam=300.))], [1]), 'X_thin_n3': lambda: scene(n, slot(.2, .5), [], [5, 11], mat(1., n=.3), extra=P), 'X_thick_n15': lambda: scene(n, slot(.2, .5), [], [5, 11], mat(1., n=1.5), extra=P),
        'X_three': lambda: scene(n, PLAIN, [(bar(3, 1.5, 1.4, .3), mat(10.)), (bar(3.1, 1.83, 1.4, .3), mat(1.)), (bar(2.9, 1.17, 1.4, .3), mat(None))]),
        'X_shell': lambda: scene(n, PLAIN, [(bar(3, 2, 1., .5), mat(1., k=1e4))]), 'X_sheets': lambda: scene(n, PLAIN, [(bar(3, 2, 1.8, .03), mat(10.)), (bar(3.2, 2.06, 1.8, .03), mat(10.))])}[n]()
