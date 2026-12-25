"""lines.py: more patches on the finest level, one along each line of cut leaves. The rule is the same for every leaf a wall cuts; no height, length or home cell enters."""
import numpy as np, runs
OPT = dict(ends=1, levels='strip')
def sets(S):
    """the leaves of each line patch"""
    return runs.runs(S, **OPT)[0]
