c1b0a	mkdir -p out && python run1.py b0m --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c1_b0m_U2.json && python run1.py b0p --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c1_b0p_U2.json && python run1.py b0m --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c1_b0m_U1.json && python run1.py b0p --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c1_b0p_U1.json
c1b0m	mkdir -p out && python run1.py b0m --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c1_b0m_Uh.json
c1b0p	mkdir -p out && python run1.py b0p --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c1_b0p_Uh.json
c1b1a	mkdir -p out && python run1.py b1m --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c1_b1m_U2.json && python run1.py b1p --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c1_b1p_U2.json && python run1.py b1m --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c1_b1m_U1.json && python run1.py b1p --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c1_b1p_U1.json
c1b1m	mkdir -p out && python run1.py b1m --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c1_b1m_Uh.json
c1b1p	mkdir -p out && python run1.py b1p --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c1_b1p_Uh.json
c1b2a	mkdir -p out && python run1.py b2m --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c1_b2m_U2.json && python run1.py b2p --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c1_b2p_U2.json && python run1.py b2m --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c1_b2m_U1.json && python run1.py b2p --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c1_b2p_U1.json
c1b2m	mkdir -p out && python run1.py b2m --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c1_b2m_Uh.json
c1b2p	mkdir -p out && python run1.py b2p --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c1_b2p_Uh.json
c1b3a	mkdir -p out && python run1.py b3m --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c1_b3m_U2.json && python run1.py b3p --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c1_b3p_U2.json && python run1.py b3m --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c1_b3m_U1.json && python run1.py b3p --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c1_b3p_U1.json
c1b3m	mkdir -p out && python run1.py b3m --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c1_b3m_Uh.json
c1b3p	mkdir -p out && python run1.py b3p --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c1_b3p_Uh.json
t1d2	mkdir -p out && python tstep.py 1 c0 --h 2 --hw 1.85,.85,.35 --lw 2 --what drag --out out/t1_c0_2.json
t1d1	mkdir -p out && python tstep.py 1 c0 --h 1 --hw 1.85,.85,.35 --lw 1 --what drag --out out/t1_c0_1.json
t1dp5	mkdir -p out && python tstep.py 1 c0 --h .5 --hw 1.85,.85,.35 --lw .5 --what drag --out out/t1_c0_.5.json
t1f0	mkdir -p out && python tstep.py 1 f0 --h 2 --hw 1.85,.85,.35 --lw 2 --what march --out out/m1_f0_2.json && python tstep.py 1 f0 --h 1 --hw 1.85,.85,.35 --lw 1 --what march --nt 4,8,16,32,64,256 --out out/m1_f0_1.json
t1f1	mkdir -p out && python tstep.py 1 f1 --h 2 --hw 1.85,.85,.35 --lw 2 --what march --out out/m1_f1_2.json && python tstep.py 1 f1 --h 1 --hw 1.85,.85,.35 --lw 1 --what march --nt 4,8,16,32,64,256 --out out/m1_f1_1.json
t1n0	mkdir -p out && python tstep.py 1 n0 --h 2 --hw 1.85,.85,.35 --lw 2 --what march --out out/m1_n0_2.json && python tstep.py 1 n0 --h 1 --hw 1.85,.85,.35 --lw 1 --what march --nt 4,8,16,32,64,256 --out out/m1_n0_1.json
t1n1	mkdir -p out && python tstep.py 1 n1 --h 2 --hw 1.85,.85,.35 --lw 2 --what march --out out/m1_n1_2.json && python tstep.py 1 n1 --h 1 --hw 1.85,.85,.35 --lw 1 --what march --nt 4,8,16,32,64,256 --out out/m1_n1_1.json
c2b0a	mkdir -p out && python run2.py b0m --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c2_b0m_U2.json && python run2.py b0p --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c2_b0p_U2.json && python run2.py b0m --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c2_b0m_U1.json && python run2.py b0p --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c2_b0p_U1.json
c2b0m	mkdir -p out && python run2.py b0m --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c2_b0m_Uh.json
c2b0p	mkdir -p out && python run2.py b0p --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c2_b0p_Uh.json
c2b1a	mkdir -p out && python run2.py b1m --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c2_b1m_U2.json && python run2.py b1p --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c2_b1p_U2.json && python run2.py b1m --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c2_b1m_U1.json && python run2.py b1p --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c2_b1p_U1.json
c2b1m	mkdir -p out && python run2.py b1m --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c2_b1m_Uh.json
c2b1p	mkdir -p out && python run2.py b1p --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c2_b1p_Uh.json
c2b2a	mkdir -p out && python run2.py b2m --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c2_b2m_U2.json && python run2.py b2p --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c2_b2p_U2.json && python run2.py b2m --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c2_b2m_U1.json && python run2.py b2p --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c2_b2p_U1.json
c2b2m	mkdir -p out && python run2.py b2m --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c2_b2m_Uh.json
c2b2p	mkdir -p out && python run2.py b2p --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c2_b2p_Uh.json
c2b3a	mkdir -p out && python run2.py b3m --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c2_b3m_U2.json && python run2.py b3p --h 2 --hw 1.85,.85,.35 --lw 2 --out out/c2_b3p_U2.json && python run2.py b3m --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c2_b3m_U1.json && python run2.py b3p --h 1 --hw 1.85,.85,.35 --lw 1 --out out/c2_b3p_U1.json
c2b3m	mkdir -p out && python run2.py b3m --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c2_b3m_Uh.json
c2b3p	mkdir -p out && python run2.py b3p --h .5 --hw 1.85,.85,.35 --lw 0.5 --out out/c2_b3p_Uh.json
t2d2	mkdir -p out && python tstep.py 2 c0 --h 2 --hw 1.85,.85,.35 --lw 2 --what drag --out out/t2_c0_2.json
t2d1	mkdir -p out && python tstep.py 2 c0 --h 1 --hw 1.85,.85,.35 --lw 1 --what drag --out out/t2_c0_1.json
t2dp5	mkdir -p out && python tstep.py 2 c0 --h .5 --hw 1.85,.85,.35 --lw .5 --what drag --out out/t2_c0_.5.json
t2f0	mkdir -p out && python tstep.py 2 f0 --h 2 --hw 1.85,.85,.35 --lw 2 --what march --out out/m2_f0_2.json && python tstep.py 2 f0 --h 1 --hw 1.85,.85,.35 --lw 1 --what march --nt 4,8,16,32,64,256 --out out/m2_f0_1.json
t2f1	mkdir -p out && python tstep.py 2 f1 --h 2 --hw 1.85,.85,.35 --lw 2 --what march --out out/m2_f1_2.json && python tstep.py 2 f1 --h 1 --hw 1.85,.85,.35 --lw 1 --what march --nt 4,8,16,32,64,256 --out out/m2_f1_1.json
t2n0	mkdir -p out && python tstep.py 2 n0 --h 2 --hw 1.85,.85,.35 --lw 2 --what march --out out/m2_n0_2.json && python tstep.py 2 n0 --h 1 --hw 1.85,.85,.35 --lw 1 --what march --nt 4,8,16,32,64,256 --out out/m2_n0_1.json
t2n1	mkdir -p out && python tstep.py 2 n1 --h 2 --hw 1.85,.85,.35 --lw 2 --what march --out out/m2_n1_2.json && python tstep.py 2 n1 --h 1 --hw 1.85,.85,.35 --lw 1 --what march --nt 4,8,16,32,64,256 --out out/m2_n1_1.json
c2f0iter	mkdir -p out && python run2.py f0 --h .5 --hw 1.85,.85,.35 --lw 0.5 --iter 1 --out out/c2_f0_Uhi.json
c2f2iter	mkdir -p out && python run2.py f2 --h .5 --hw 1.85,.85,.35 --lw 0.5 --iter 1 --out out/c2_f2_Uhi.json
c2n0iter	mkdir -p out && python run2.py n0 --h .5 --hw 1.85,.85,.35 --lw 0.5 --iter 1 --out out/c2_n0_Uhi.json
