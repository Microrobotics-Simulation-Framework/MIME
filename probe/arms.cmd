m2	python march.py m-mid2.npz straight-mid-b fields=chi+lay0+lay1c+film1c nst=20
m0	python march.py m-mid0.npz straight-mid-b fields=chi+lay nst=32
m1	python march.py m-mid1.npz straight-mid-b fields=chi+lay0+lay1c nst=20
md0	python march.py m-dense0.npz straight-dense-b fields=chi+lay nst=16
md2	python march.py m-dense2.npz straight-dense-b fields=chi+lay0+lay1c nst=8 stops=d,1e-6
