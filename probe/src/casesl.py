"""casesl.py: 12 fresh poses (seed 70451; off uniform (12, 3), then d normal (12, 3) made unit), gap 0.03, nest at the gap: names hPLl. Other names go to cases3."""
import re, numpy as np, cases3
g = np.random.default_rng(70451); OFF = g.random((12, 3)); DIR = g.standard_normal((12, 3)); DIR /= np.linalg.norm(DIR, axis=1)[:, None]
g = np.random.default_rng(81277); OF2 = g.random((12, 3)); DI2 = g.standard_normal((12, 3)); DI2 /= np.linalg.norm(DI2, axis=1)[:, None]      # names kPLl: a second fresh set
g = np.random.default_rng(93127); OF3 = g.random((12, 3)); DI3 = g.standard_normal((12, 3)); DI3 /= np.linalg.norm(DI3, axis=1)[:, None]      # names jPLl: a third fresh set
def case(k):
    m = re.fullmatch(r'[hkj](\d+)L(\d)', k)
    if not m: return cases3.case(k)
    p, L = int(m[1]), int(m[2]); off, d = dict(h=OFF, k=OF2, j=OF3)[k[0]][p], dict(h=DIR, k=DI2, j=DI3)[k[0]][p]; ecc = 3.97; return dict(off=off, d=d, ecc=ecc, gap=.03, L=L, nest=off + (ecc + 3 + .015) * d)
