n8_cut	mkdir -p out && python ds.py n8 --cut weak:1 --out out/n8_cut.json
n8_ctr	mkdir -p out && python ds.py n8 --cut strong:1 --out out/n8_ctr.json
n8_near	mkdir -p out && python ds.py n8 --near 3 --out out/n8_near.json
xa_z	mkdir -p out && python ds.py xa_z --near 3 --out out/xa_z.json
xa_k12	mkdir -p out && python ds.py xa_z --kcut 1e-12 --out out/xa_k12.json
xa_k8	mkdir -p out && python ds.py xa_z --kcut 1e-8 --out out/xa_k8.json
xa_k6	mkdir -p out && python ds.py xa_z --kcut 1e-6 --out out/xa_k6.json
xa_cut	mkdir -p out && python ds.py xa_z --cut weak:5 --out out/xa_cut.json
n17	mkdir -p out && python ds.py n17 --near 3 --out out/n17.json
n19	mkdir -p out && python ds.py n19 --out out/n19.json
n21	mkdir -p out && python ds.py n21 --out out/n21.json
n11	mkdir -p out && python ds.py n11 --out out/n11.json
n17_k8	mkdir -p out && python ds.py n17 --kcut 1e-8 --out out/n17_k8.json
n19_k8	mkdir -p out && python ds.py n19 --kcut 1e-8 --out out/n19_k8.json
n21_k8	mkdir -p out && python ds.py n21 --kcut 1e-8 --out out/n21_k8.json
n11_k8	mkdir -p out && python ds.py n11 --kcut 1e-8 --out out/n11_k8.json
n17_cut	mkdir -p out && python ds.py n17 --cut weak:5 --out out/n17_cut.json
n11_cut	mkdir -p out && python ds.py n11 --cut weak:5 --out out/n11_cut.json
xe_m6	mkdir -p out && python ds.py xe_m6 --out out/xe_m6.json
xe_t13	mkdir -p out && python ds.py xe_m6 --tol 1e-13 --out out/xe_t13.json
o1	mkdir -p out && python ds.py o1 --out out/o1.json
o5	mkdir -p out && python ds.py o5 --out out/o5.json
o14	mkdir -p out && python ds.py o14 --out out/o14.json
n3	mkdir -p out && python ds.py n3 --out out/n3.json
n1	mkdir -p out && python ds.py n1 --out out/n1.json
n7	mkdir -p out && python ds.py n7 --out out/n7.json
n15	mkdir -p out && python ds.py n15 --out out/n15.json
n8_cut2	mkdir -p out && python ds.py n8 --cut weak:2 --out out/n8_cut2.json
