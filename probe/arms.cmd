c1b	mkdir -p out && python run1.py n0 --out out/c1_n0_base.json && python run1.py f0 --h 2 --lw 2 --out out/c1_f0_U2.json && python run2.py f0 --h 2 --lw 2 --fields 1 --iter 1 --out out/c2_f0_U2.json && python where.py f0 2 1.5,.75,.375 1 && python run2.py b0m --iter 1 --out out/c2_b0m_base.json && python run2.py b0p --out out/c2_b0p_base.json
c1h	mkdir -p out && python run1.py f0 --h .5 --lw .5 --out out/c1_f0_Uh.json
c2h	mkdir -p out && python run2.py f0 --h .5 --lw .5 --fields 1 --out out/c2_f0_Uh.json
c2i	mkdir -p out && python run2.py f1 --h .5 --lw .5 --iter 1 --out out/c2_f1_Uhi.json
