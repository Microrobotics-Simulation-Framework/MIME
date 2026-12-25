c0L5	mkdir -p out && python -W ignore dset.py j0L5 --mode cmp --out out/cmp_j0L5.json; python -W ignore dset.py j1L5 --mode cmp --out out/cmp_j1L5.json
c2L5	mkdir -p out && python -W ignore dset.py j2L5 --mode cmp --out out/cmp_j2L5.json
c0L7	mkdir -p out && python -W ignore dset.py j0L7 --mode cmp --out out/cmp_j0L7.json
c1L7	mkdir -p out && python -W ignore dset.py j1L7 --mode cmp --out out/cmp_j1L7.json
s0L3	mkdir -p out && python -W ignore dset.py j0L3 --mode same --out out/same_j0L3.json; python -W ignore dset.py j1L5 --mode same --out out/same_j1L5.json
t7	mkdir -p out && python -W ignore dset.py h0L7 --mode mem --trace 1 --steps 12 --form old --out out/trace_h0L7_old.json && python -W ignore dset.py h0L7 --mode mem --trace 1 --steps 12 --form new --out out/trace_h0L7_new.json; python -W ignore dset.py h0L3 --mode mem --steps 12 --plant 1e8 --trace 1 --out out/plant_h0L3.json
