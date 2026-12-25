"""run lists for sfml.py"""
ARMS = {}
for n in (4, 8, 16, 32):
    ARMS["c%d" % n] = "--ninv %d" % n
for n in (4, 8, 16):
    ARMS["f2n%d" % n] = "--gap 1e-2 --ninv %d" % n
    ARMS["f3n%d" % n] = "--gap 1e-3 --ninv %d" % n
ARMS["cap16"] = "--ninv 16 --delta 1e-10"
