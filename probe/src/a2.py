"""(A): node velocities as vectors, mid-step cofactor, same mesh, law and stiffness scale as c2.py. Disc only."""
import sys
import numpy as np
import el2b

if __name__ == "__main__":
    ratio = float(sys.argv[1])
    for spt in (15, 30, 60, 120, 240):
        # el2b: dt = 1, spin 2 pi / spt, mu = rho (3 / (Nper dt))^2 ; want wave speed = rim speed / ratio
        cs = (2 * np.pi / spt) / ratio
        el2b.run("ln", "mid", 3.0 / cs, steps=5 * spt, turns_steps=spt)
