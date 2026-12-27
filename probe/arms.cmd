ex12b	python fem2.py exact 12 12 .4 2.5
ex12c	python fem2.py exact 12 12 .2 2
ex16	python fem2.py exact 16 14 .4 2
ex16b	python fem2.py exact 16 14 .2 2.5
cl12	python fem2.py close-mid-b 12 12 cl12.npz
cl16	python fem2.py close-mid-b 16 14 cl16.npz
gr12	python fem2.py graze-mid-b 12 12 gr12.npz
gr12o	python fem2.py graze-mid-b 12 12 gr12o.npz --old
gr16	python fem2.py graze-mid-b 16 14 gr16.npz
dd12	python fem2.py drift-dense-b 12 12 dd12.npz
fm12	python fem2.py facem-mid-b 12 12 fm12.npz
sw12	python fem2.py screwrun-mid-b 12 10 sw12.npz
sw16	python fem2.py screwrun-mid-b 16 12 sw16.npz
sw12d	python fem2.py screwrun-dense-b 12 12 sw12d.npz
sw16d	python fem2.py screwrun-dense-b 16 14 sw16d.npz
sc24	python fem2.py screw 24 12 4 0 sc24.npz
sc20t	python fem2.py screw 20 12 4 33 sc20t.npz
sd24	python fem2.py screw 24 12 16 0 sd24.npz
sd24t	python fem2.py screw 24 12 16 33 sd24t.npz
