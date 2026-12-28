mid	python march.py c1-mid.npz straight-mid-b
midcar	python march.py c1-midcar.npz straight-mid-b nst=14 carry=1 stops=d iters=0
midU	python march.py c1-midU.npz straight-mid-b nst=24 tie=0 stops=d iters=0
midB	python march.py c1-midB.npz straight-mid-b nst=14 fields=chi+film+lay stops=d iters=0
denseU	python march.py c1-denseU.npz straight-dense-b nst=20 tie=0 stops=d iters=0
