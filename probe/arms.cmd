ex12	python fem2.py exact 12 12 .4 1.5
ex12b	python fem2.py exact 12 12 .4 2.5
ex16	python fem2.py exact 16 14 .4 2
ex16b	python fem2.py exact 16 14 .3 2.5
sc16	python fem2.py screw 16 10 4 0 sc16.npz
sc16t	python fem2.py screw 16 10 4 20 sc16t.npz
sc20	python fem2.py screw 20 12 4 0 sc20.npz
sd16	python fem2.py screw 16 10 16 0 sd16.npz
sd20	python fem2.py screw 20 12 16 0 sd20.npz
cl12	python fem2.py close-mid-b 12 12 cl12.npz
dd12	python fem2.py drift-dense-b 12 12 dd12.npz
fm12	python fem2.py facem-mid-b 12 12 fm12.npz
fmt1	python tmac2.py facem-mid-b 1 12 32 fmt1.npz
pw1	python tmac2.py passw-mid-b 1 12 32 pw1.npz
pw2	python tmac2.py passw-mid-b 2 24 32 pw2.npz
pn1	python tmac2.py passn-mid-b 1 12 32 pn1.npz
pw0	python tmac2.py passw-mid-b 1 12 32 pw0.npz 1e-6 one
pn0	python tmac2.py passn-mid-b 1 12 32 pn0.npz 1e-6 one
cl12o	python fem2.py graze-mid-b 12 12 gro.npz --old
gr12	python fem2.py graze-mid-b 12 12 gr12.npz
