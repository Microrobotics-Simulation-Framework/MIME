"""lines.py: more patches on the finest level, along lines of cut leaves. The rule is the same for every leaf a wall cuts; no height, length or home cell enters."""
import runs
KIND = 'stripE'
def sets(S):
    """the leaves of each line patch"""
    return runs.sets(S, KIND)[0]
