ecc	mkdir -p out && python cases.py --case ecc --g 1e-2 1e-3 1e-4 --ninv 2 4 8 --kind herm quint --out out/ecc.jsonl
eccob	mkdir -p out && python cases.py --case eccob --g 1e-2 1e-3 --ninv 2 4 8 --kind herm quint --out out/eccob.jsonl
two	mkdir -p out && python cases.py --case two --g 1e-1 1e-2 1e-3 --ninv 2 4 8 --kind herm quint --out out/two.jsonl
three	mkdir -p out && python cases.py --case three --g 1e-2 1e-3 --ninv 2 4 8 --kind herm quint --out out/three.jsonl
elt	mkdir -p out && python cases.py --case elt --g 1e-1 1e-2 1e-3 --ninv 2 4 8 16 --kind herm quint --out out/elt.jsonl
els	mkdir -p out && python cases.py --case els --g 1e-2 1e-3 --ninv 2 4 8 --kind herm quint --out out/els.jsonl
corner	mkdir -p out && python cases.py --case corner --g 1e-2 1e-3 --ninv 2 4 8 16 --kind herm quint --out out/corner.jsonl
boxdisc	mkdir -p out && python cases.py --case boxdisc --g 5e-2 1e-2 1e-3 --ninv 2 4 8 16 32 --kind herm quint --out out/boxdisc.jsonl
flata	mkdir -p out && python cases.py --case flat --g 5e-2 2e-2 --ninv 2 4 8 16 32 --kind herm quint --out out/flata.jsonl
flatb	mkdir -p out && python cases.py --case flat --g 1e-2 1e-3 --ninv 2 4 8 16 32 --kind herm --out out/flatb.jsonl
fin	mkdir -p out && python cases.py --case fin --g 5e-2 1e-2 --ninv 2 4 8 16 32 --kind herm quint --out out/fin.jsonl
conc	mkdir -p out && python cases.py --case conc --g 0.1 --alpha 0 30 100 300 1000 --ninv 2 4 8 16 --out out/conc.jsonl
massdisc	mkdir -p out && python cases.py --case boxdisc --g 5e-2 2e-2 --alpha 50 150 500 --ninv 2 4 8 16 32 --out out/massdisc.jsonl
massflat	mkdir -p out && python cases.py --case flat --g 5e-2 --alpha 0 60 200 --ninv 2 4 8 16 32 --out out/massflat.jsonl
wquad	mkdir -p out && python cases.py --case ecc --g 1e-2 1e-3 --ninv 2 8 --wk quad --out out/wquad.jsonl
wsl01	mkdir -p out && python cases.py --case ecc --g 1e-2 1e-3 --ninv 2 8 --wk slope1.01 --out out/wsl01.jsonl
wsl10	mkdir -p out && python cases.py --case ecc --g 1e-2 1e-3 --ninv 2 8 --wk slope1.1 --out out/wsl10.jsonl
nolift	mkdir -p out && python cases.py --case ecc --g 1e-2 1e-3 --ninv 2 4 8 --nolift --out out/nolift.jsonl
