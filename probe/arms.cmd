r_n8_base	mkdir -p out && python d2.py n8 out/r_n8_base.json --seeds 4
r_n8_weak2	mkdir -p out && python d2.py n8 out/r_n8_weak2.json --cut weak:2 --seeds 4
r_n8_strong2	mkdir -p out && python d2.py n8 out/r_n8_strong2.json --cut strong:2 --seeds 4
r_n8_weak1	mkdir -p out && python d2.py n8 out/r_n8_weak1.json --cut weak:1 --seeds 4
r_n8_rank32	mkdir -p out && python d2.py n8 out/r_n8_rank32.json --cut rank:3:2 --seeds 4
r_n8_patch	mkdir -p out && python d2.py n8 out/r_n8_patch.json --kcut 1e-8 --where patch --seeds 4
r_n11_base	mkdir -p out && python d2.py n11 out/r_n11_base.json --seeds 4
r_n11_weak1	mkdir -p out && python d2.py n11 out/r_n11_weak1.json --cut weak:1 --seeds 4
r_n11_strong2	mkdir -p out && python d2.py n11 out/r_n11_strong2.json --cut strong:2 --seeds 4
r_n11_patch	mkdir -p out && python d2.py n11 out/r_n11_patch.json --kcut 1e-8 --where patch --seeds 4
r_n17_base	mkdir -p out && python d2.py n17 out/r_n17_base.json --seeds 4
r_n17_weak1	mkdir -p out && python d2.py n17 out/r_n17_weak1.json --cut weak:1 --seeds 4
r_n17_strong5	mkdir -p out && python d2.py n17 out/r_n17_strong5.json --cut strong:5 --seeds 4
r_n17_patch	mkdir -p out && python d2.py n17 out/r_n17_patch.json --kcut 1e-8 --where patch --seeds 4
r_n17_all	mkdir -p out && python d2.py n17 out/r_n17_all.json --kcut 1e-8 --where all --seeds 4
r_n19_base	mkdir -p out && python d2.py n19 out/r_n19_base.json --seeds 4
r_n19_weak1	mkdir -p out && python d2.py n19 out/r_n19_weak1.json --cut weak:1 --seeds 4
r_n19_weak5	mkdir -p out && python d2.py n19 out/r_n19_weak5.json --cut weak:5 --seeds 4
r_n19_rank24	mkdir -p out && python d2.py n19 out/r_n19_rank24.json --cut rank:2:4 --seeds 4
r_n19_strong5	mkdir -p out && python d2.py n19 out/r_n19_strong5.json --cut strong:5 --seeds 4
r_n19_patch	mkdir -p out && python d2.py n19 out/r_n19_patch.json --kcut 1e-8 --where patch --seeds 4
r_n21_base	mkdir -p out && python d2.py n21 out/r_n21_base.json --seeds 4
r_n21_weak5	mkdir -p out && python d2.py n21 out/r_n21_weak5.json --cut weak:5 --seeds 4
r_n21_weak1	mkdir -p out && python d2.py n21 out/r_n21_weak1.json --cut weak:1 --seeds 4
r_n21_rank24	mkdir -p out && python d2.py n21 out/r_n21_rank24.json --cut rank:2:4 --seeds 4
r_n21_rank21	mkdir -p out && python d2.py n21 out/r_n21_rank21.json --cut rank:2:1 --seeds 4
r_n21_rank31	mkdir -p out && python d2.py n21 out/r_n21_rank31.json --cut rank:3:1 --seeds 4
r_n21_rank41	mkdir -p out && python d2.py n21 out/r_n21_rank41.json --cut rank:4:1 --seeds 4
r_n21_rank51	mkdir -p out && python d2.py n21 out/r_n21_rank51.json --cut rank:5:1 --seeds 4
r_n21_strong5	mkdir -p out && python d2.py n21 out/r_n21_strong5.json --cut strong:5 --seeds 4
r_n21_patch	mkdir -p out && python d2.py n21 out/r_n21_patch.json --kcut 1e-8 --where patch --seeds 4
r_xa_z_base	mkdir -p out && python d2.py xa_z out/r_xa_z_base.json --seeds 4
r_xa_z_weak1	mkdir -p out && python d2.py xa_z out/r_xa_z_weak1.json --cut weak:1 --seeds 4
r_xa_z_strong1	mkdir -p out && python d2.py xa_z out/r_xa_z_strong1.json --cut strong:1 --seeds 4
r_xa_z_rank24	mkdir -p out && python d2.py xa_z out/r_xa_z_rank24.json --cut rank:2:4 --seeds 4
r_xa_z_patch	mkdir -p out && python d2.py xa_z out/r_xa_z_patch.json --kcut 1e-8 --where patch --seeds 4
r_xa_p3_base	mkdir -p out && python d2.py xa_p3 out/r_xa_p3_base.json --seeds 4
r_xa_p3_weak1	mkdir -p out && python d2.py xa_p3 out/r_xa_p3_weak1.json --cut weak:1 --seeds 4
r_xa_p3_strong1	mkdir -p out && python d2.py xa_p3 out/r_xa_p3_strong1.json --cut strong:1 --seeds 4
r_o7_base	mkdir -p out && python d2.py o7 out/r_o7_base.json --seeds 4
r_o7_weak2	mkdir -p out && python d2.py o7 out/r_o7_weak2.json --cut weak:2 --seeds 4
r_o7_strong2	mkdir -p out && python d2.py o7 out/r_o7_strong2.json --cut strong:2 --seeds 4
r_o7_rank21	mkdir -p out && python d2.py o7 out/r_o7_rank21.json --cut rank:2:1 --seeds 4
r_o13_base	mkdir -p out && python d2.py o13 out/r_o13_base.json --seeds 4
r_o13_weak1	mkdir -p out && python d2.py o13 out/r_o13_weak1.json --cut weak:1 --seeds 4
r_o13_weak2	mkdir -p out && python d2.py o13 out/r_o13_weak2.json --cut weak:2 --seeds 4
r_o13_strong2	mkdir -p out && python d2.py o13 out/r_o13_strong2.json --cut strong:2 --seeds 4
r_o13_patch	mkdir -p out && python d2.py o13 out/r_o13_patch.json --kcut 1e-8 --where patch --seeds 4
r_xe_m3_base	mkdir -p out && python d2.py xe_m3 out/r_xe_m3_base.json --seeds 4
r_n16_base	mkdir -p out && python d2.py n16 out/r_n16_base.json --seeds 4
r_n0_base	mkdir -p out && python d2.py n0 out/r_n0_base.json --seeds 4
r_n9_base	mkdir -p out && python d2.py n9 out/r_n9_base.json --seeds 4
