"""closing-gap law p = p0 / (exp(z) - 1), z = gap / s: pressure over p0, slope, stored energy over p0 s; keeps the float type"""
import numpy as np
def pressure(z): return 1 / np.expm1(np.minimum(z, z.dtype.type(80)))
def slope(z): p = pressure(z); return p * (1 + p)
def stored(z): return np.where(z < .6931471805599453, -np.log(-np.expm1(-np.minimum(z, 1.))), -np.log1p(-np.exp(-np.maximum(z, .5))))
