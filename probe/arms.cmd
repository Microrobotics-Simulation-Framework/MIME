sl0	python run.py out.jsonl film:1e-2+film:1e-3+film:1e-4+film:1e-5+film:1e-6+film:1e-7+film:1e-8 S/L/N/Q/R/T C0.2,H,1e-3 C0.71,H,1e-3 C-1.3,H,1e-3
sl1	python run.py out.jsonl film:1e-2+film:1e-3+film:1e-4+film:1e-5+film:1e-6+film:1e-7+film:1e-8 S/L/N/Q/R/T C0.2,H,1e-2 C0.71,H,1e-2 C-1.3,H,1e-2
sl2	python run.py out.jsonl film:1e-2+film:1e-3+film:1e-4+film:1e-5+film:1e-6+film:1e-7+film:1e-8 S/L/N/Q/R/T C0.2,H,1e-1 C0.71,H,1e-1 C-1.3,H,1e-1
sl3	python run.py out.jsonl film:1e-2+film:1e-3+film:1e-4+film:1e-5+film:1e-6+film:1e-7+film:1e-8 S/L/N/Q/R/T C0.2,H,.5 C0.71,H,.5 C-1.3,H,.5
al	python run.py out.jsonl film:1e-2+film:1e-3+film:1e-4+film:1e-5+film:1e-6+film:1e-7+film:1e-8 S/N/Q/R/T .37:.3:0 .37:H:0 0:.3:0
dk0	python run.py out.jsonl disc:1e-2+disc:1e-3+disc:1e-4+disc:1e-5+disc:1e-6 S/N/Q/R/T 0:.3:0 .37:.3:0 .5:0:0 .37:G:0
dk1	python run.py out.jsonl disc:1e-2+disc:1e-3+disc:1e-4+disc:1e-5+disc:1e-6 S/N/Q/R/T r0 r1 r2 r3 r4
dk2	python run.py out.jsonl disc:1e-2+disc:1e-3+disc:1e-4+disc:1e-5+disc:1e-6 S/N/Q/R/T r5 r6 r7 C0.2,H,.1 C0.2,H,.5
tipb	python run.py out.jsonl disc:0.01 S/N/Q/R/T L=6 T18,0,1e-3,2.5 T18,0,1e-4,2.5 T18,0,1e-5,2.5 T18,0,1e-6,2.5 T18,0,1e-7,2.5 T18,0,1e-8,2.5 T18,0,1e-9,2.5 T18,0,1e-10,2.5 T18,0,1e-11,2.5 T18,0,1e-12,2.5
tipn27	python run.py out.jsonl notch:1.5 S/N/Q/R/T L=3 T0,9,1e-3,-2.0 T0,9,1e-4,-2.0 T0,9,1e-5,-2.0 T0,9,1e-6,-2.0 T0,9,1e-7,-2.0 T0,9,1e-8,-2.0 T0,9,1e-9,-2.0 T0,9,1e-10,-2.0 T0,9,1e-11,-2.0 T0,9,1e-12,-2.0
tipn9	python run.py out.jsonl notch:0.5 S/N/Q/R/T L=3 T0,9,1e-3,-2.0 T0,9,1e-4,-2.0 T0,9,1e-5,-2.0 T0,9,1e-6,-2.0 T0,9,1e-7,-2.0 T0,9,1e-8,-2.0 T0,9,1e-9,-2.0 T0,9,1e-10,-2.0 T0,9,1e-11,-2.0 T0,9,1e-12,-2.0
p_r0	python run.py out.jsonl disc:0.001 S/N/Q/R/T eig=0 L=7 r0 r1 r2
p_r1	python run.py out.jsonl disc:0.001 S/N/Q/R/T eig=0 L=7 r3 r4 r5
p_r2	python run.py out.jsonl disc:0.001 S/N/Q/R/T eig=0 L=7 r6 r7 r8
p_r3	python run.py out.jsonl disc:0.001 S/N/Q/R/T eig=0 L=7 r9 r10 r11
p_r4	python run.py out.jsonl disc:0.001 S/N/Q/R/T eig=0 L=7 r12 r13 r14
p_r5	python run.py out.jsonl disc:0.001 S/N/Q/R/T eig=0 L=7 r15 r16 r17
p_r6	python run.py out.jsonl disc:0.001 S/N/Q/R/T eig=0 L=7 r18 r19 r20
p_r7	python run.py out.jsonl disc:0.001 S/N/Q/R/T eig=0 L=7 r21 r22 r23
p_a0	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 V0,0,1e-9,0.443630 V0,0,1e-9,1.397052 V0,0,1e-9,0.359369
p_a1	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 V0,0,1e-9,0.345629 V0,0,1e-9,0.579348 V0,0,1e-9,0.415842
p_a2	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 V0,0,1e-9,1.018511 V0,0,1e-9,0.257659 V0,0,1e-9,1.327944
p_a3	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 V0,0,1e-9,1.275639 V0,0,1e-9,0.103873 V0,0,1e-9,0.841809
p_s0	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 0@0 1e-6@0 1e-5@0 1e-4@0
p_s1	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 3e-4@0 .001@0 .002@0 .003@0
p_s2	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 .005@0 .001@.001 .001@.01
p_c	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 V0,0,1e-6,0.7853981633974483 V0,0,1e-8,0.7853981633974483 V0,0,1e-10,0.7853981633974483 V0,0,1e-12,0.7853981633974483
p_d	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 V0,0.01,1e-9,0.6 V0,0.01,1e-9,1.2 V0,0.01,1e-7,0.6 V0,0.01,1e-11,0.6
sm3	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 V0,0.01,1e-3,.6 V0,0.01,1e-3,1.2
sm9	python run.py out.jsonl disc:0.01 S/N/Q/R/T eig=0 L=6 V0,0.01,1e-9,.6 V0,0.01,1e-9,1.2
gr	python run.py out.jsonl slot:1e-2:4.5+slot:1e-3:4.5+slot:1e-4:4.5+slot:1e-5:4.5+slot:1e-6:4.5+slot:1e-7:4.5+slot:1e-8:4.5 S/N/Q/R/T .37:.2:0 0:.2:0 P0,6.63,1e-2 P0,6.63,1e-1 P0,6.63,.5
el	python run.py out.jsonl ell:1e-2+ell:1e-3+ell:1e-4+ell:1e-5+ell:1e-6+ell:1e-7+ell:1e-8 S/N/Q/R/T H:H:0 H:.3:0 .37:.3:0 .7:.8:0 P-17.4,.4,.01 P-17.4,.4,.3
we	python run.py out.jsonl notch:1e-1+notch:1e-2+notch:1e-3+notch:1e-4+notch:1e-5+notch:1e-6+notch:1e-7+notch:1e-8 S/N/Q/R/T .37:.2:0 0:.2:0 P.4,9.3,.05 P.4,9.3,.4
cb0	python run.py out.jsonl comb:1e-2:1e-3+comb:1e-3:1e-3+comb:1e-4:1e-3+comb:1e-5:1e-3+comb:1e-6:1e-3+comb:1e-7:1e-3+comb:1e-8:1e-3 S/N/Q/R/T .5:.2:0 P0,6.63,.1
cb1	python run.py out.jsonl comb:1e-2:1e-6+comb:1e-3:1e-6+comb:1e-4:1e-6+comb:1e-5:1e-6+comb:1e-6:1e-6+comb:1e-7:1e-6+comb:1e-8:1e-6 S/N/Q/R/T .5:.2:0 P0,6.63,.1
cb2	python run.py out.jsonl comb:1e-2:1e-2+comb:1e-3:1e-3+comb:1e-4:1e-4+comb:1e-5:1e-5+comb:1e-6:1e-6+comb:1e-7:1e-7+comb:1e-8:1e-8 S/N/Q/R/T .5:.2:0 P0,6.63,.1
cb3	python run.py out.jsonl comb:1e-2:0.3+comb:1e-3:0.3+comb:1e-4:0.3+comb:1e-5:0.3+comb:1e-6:0.3+comb:1e-7:0.3+comb:1e-8:0.3 S/N/Q/R/T .5:.2:0 P0,6.63,.1
fl0	python run.py out.jsonl film:1e-4 S/N/Q/R/T V.3,0,-1e-05,.1 V.3,0,-1.0000000000000001e-07,.1 V.3,0,-1e-10,.1 V.3,0,1e-10,.1 V.3,0,1.0000000000000001e-07,.1 V.3,0,1e-05,.1 V.3,0,5e-05,.1 V.3,0,-1e-05,.5 V.3,0,-1.0000000000000001e-07,.5 V.3,0,-1e-10,.5 V.3,0,1e-10,.5 V.3,0,1.0000000000000001e-07,.5 V.3,0,1e-05,.5 V.3,0,5e-05,.5
fl1	python run.py out.jsonl film:1e-6 S/N/Q/R/T V.3,0,-1e-07,.1 V.3,0,-1e-09,.1 V.3,0,-1e-12,.1 V.3,0,1e-12,.1 V.3,0,1e-09,.1 V.3,0,1e-07,.1 V.3,0,5e-07,.1 V.3,0,-1e-07,.5 V.3,0,-1e-09,.5 V.3,0,-1e-12,.5 V.3,0,1e-12,.5 V.3,0,1e-09,.5 V.3,0,1e-07,.5 V.3,0,5e-07,.5
