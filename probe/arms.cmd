c_n11_weak1	mkdir -p out && python d2.py n11 out/c_n11_weak1.json --cut weak:1
c_n11_weak2	mkdir -p out && python d2.py n11 out/c_n11_weak2.json --cut weak:2
c_n11_weak5	mkdir -p out && python d2.py n11 out/c_n11_weak5.json --cut weak:5
c_n11_strong2	mkdir -p out && python d2.py n11 out/c_n11_strong2.json --cut strong:2
c_n11_rank32	mkdir -p out && python d2.py n11 out/c_n11_rank32.json --cut rank:3:2
c_n8_weak1	mkdir -p out && python d2.py n8 out/c_n8_weak1.json --cut weak:1
c_n8_strong2	mkdir -p out && python d2.py n8 out/c_n8_strong2.json --cut strong:2
c_n8_strong5	mkdir -p out && python d2.py n8 out/c_n8_strong5.json --cut strong:5
c_n8_rank32	mkdir -p out && python d2.py n8 out/c_n8_rank32.json --cut rank:3:2
c_n8_weak5	mkdir -p out && python d2.py n8 out/c_n8_weak5.json --cut weak:5
c_xa_z_weak1	mkdir -p out && python d2.py xa_z out/c_xa_z_weak1.json --cut weak:1
c_xa_z_weak5	mkdir -p out && python d2.py xa_z out/c_xa_z_weak5.json --cut weak:5
c_xa_z_strong1	mkdir -p out && python d2.py xa_z out/c_xa_z_strong1.json --cut strong:1
c_xa_z_strong5	mkdir -p out && python d2.py xa_z out/c_xa_z_strong5.json --cut strong:5
c_xa_z_rank24	mkdir -p out && python d2.py xa_z out/c_xa_z_rank24.json --cut rank:2:4
c_xa_p3_weak1	mkdir -p out && python d2.py xa_p3 out/c_xa_p3_weak1.json --cut weak:1
c_xa_p3_weak5	mkdir -p out && python d2.py xa_p3 out/c_xa_p3_weak5.json --cut weak:5
c_xa_p3_strong5	mkdir -p out && python d2.py xa_p3 out/c_xa_p3_strong5.json --cut strong:5
c_o7_weak1	mkdir -p out && python d2.py o7 out/c_o7_weak1.json --cut weak:1
c_o7_weak2	mkdir -p out && python d2.py o7 out/c_o7_weak2.json --cut weak:2
c_o7_weak5	mkdir -p out && python d2.py o7 out/c_o7_weak5.json --cut weak:5
c_o7_strong2	mkdir -p out && python d2.py o7 out/c_o7_strong2.json --cut strong:2
c_n17_weak1	mkdir -p out && python d2.py n17 out/c_n17_weak1.json --cut weak:1
c_n17_weak5	mkdir -p out && python d2.py n17 out/c_n17_weak5.json --cut weak:5
c_n17_strong5	mkdir -p out && python d2.py n17 out/c_n17_strong5.json --cut strong:5
c_n21_weak1	mkdir -p out && python d2.py n21 out/c_n21_weak1.json --cut weak:1
c_n21_weak5	mkdir -p out && python d2.py n21 out/c_n21_weak5.json --cut weak:5
c_n21_strong5	mkdir -p out && python d2.py n21 out/c_n21_strong5.json --cut strong:5
c_n19_weak5	mkdir -p out && python d2.py n19 out/c_n19_weak5.json --cut weak:5
c_xe_m6_weak5	mkdir -p out && python d2.py xe_m6 out/c_xe_m6_weak5.json --cut weak:5
c_n0_weak5	mkdir -p out && python d2.py n0 out/c_n0_weak5.json --cut weak:5
c_o1_weak5	mkdir -p out && python d2.py o1 out/c_o1_weak5.json --cut weak:5
c_n9_weak5	mkdir -p out && python d2.py n9 out/c_n9_weak5.json --cut weak:5
c_n15_weak5	mkdir -p out && python d2.py n15 out/c_n15_weak5.json --cut weak:5
e_n8_patch	mkdir -p out && python d2.py n8 out/e_n8_patch.json --kcut 1e-8 --where patch
e_n8_all	mkdir -p out && python d2.py n8 out/e_n8_all.json --kcut 1e-8 --where all
e_n11_patch	mkdir -p out && python d2.py n11 out/e_n11_patch.json --kcut 1e-8 --where patch
e_n11_all	mkdir -p out && python d2.py n11 out/e_n11_all.json --kcut 1e-8 --where all
e_n17_patch	mkdir -p out && python d2.py n17 out/e_n17_patch.json --kcut 1e-8 --where patch
e_n17_all	mkdir -p out && python d2.py n17 out/e_n17_all.json --kcut 1e-8 --where all
e_n19_patch	mkdir -p out && python d2.py n19 out/e_n19_patch.json --kcut 1e-8 --where patch
e_n19_all	mkdir -p out && python d2.py n19 out/e_n19_all.json --kcut 1e-8 --where all
e_n21_patch	mkdir -p out && python d2.py n21 out/e_n21_patch.json --kcut 1e-8 --where patch
e_n21_all	mkdir -p out && python d2.py n21 out/e_n21_all.json --kcut 1e-8 --where all
e_xa_z_patch	mkdir -p out && python d2.py xa_z out/e_xa_z_patch.json --kcut 1e-8 --where patch
e_xa_z_all	mkdir -p out && python d2.py xa_z out/e_xa_z_all.json --kcut 1e-8 --where all
e_o7_patch	mkdir -p out && python d2.py o7 out/e_o7_patch.json --kcut 1e-8 --where patch
e_o7_all	mkdir -p out && python d2.py o7 out/e_o7_all.json --kcut 1e-8 --where all
e_n0_patch	mkdir -p out && python d2.py n0 out/e_n0_patch.json --kcut 1e-8 --where patch
e_n0_all	mkdir -p out && python d2.py n0 out/e_n0_all.json --kcut 1e-8 --where all
e_xe_m6_patch	mkdir -p out && python d2.py xe_m6 out/e_xe_m6_patch.json --kcut 1e-8 --where patch
e_xe_m6_all	mkdir -p out && python d2.py xe_m6 out/e_xe_m6_all.json --kcut 1e-8 --where all
