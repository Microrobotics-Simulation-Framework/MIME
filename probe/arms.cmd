k1	for s in kball1 kball1e4 kblock; do python -W ignore run.py $s n=6 top=8; done; mv out/kball1_h1_hb0.5.npz out/kball1.npz; python -W ignore run.py kball n=7 top=7 tag=kball-n7
