r6sol-m1	python marchs.py out/r.json scene=straight-dense-c runs=G:c:1e-2,G:c:1e-3 most=150
r6sol-m2	python marchs.py out/r.json scene=straight-dense-c runs=G:c:1e-4 most=250
r6sol-m3	python marchs.py out/r.json scene=straight-dense-c runs=L1:c:1e-4,L5:c:1e-3,L10:c:1e-2,L10:c:1e-3,L10:c:1e-4 most=120
r6sol-m4	python marchs.py out/r.json scene=straight-dense-c runs=L30:c:1e-3,L30:z:1e-3 most=150
r6sol-m5	python marchs.py out/r.json scene=straight-mid-b runs=G:c:1e-2,G:c:1e-3,G:z:1e-3,G:e:1e-3 most=150
r6sol-m6	python marchs.py out/r.json scene=straight-mid-b runs=G:c:1e-4,L5:c:1e-3,L10:c:1e-3,L10:c:1e-4 most=250
r6sol-m7	python marchs.py out/r.json scene=turned-dense-c ntet=3 runs=G:c:1e-2,G:c:1e-3,L10:c:1e-3 most=150
