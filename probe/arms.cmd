tipb	python run.py out.jsonl disc:0.01 S/N L=6 T18,0,1e-3,2.5 T18,0,1e-4,2.5 T18,0,1e-5,2.5 T18,0,1e-6,2.5 T18,0,1e-7,2.5 T18,0,1e-8,2.5 T18,0,1e-9,2.5 T18,0,1e-10,2.5 T18,0,1e-11,2.5 T18,0,1e-12,2.5
tipn27	python run.py out.jsonl notch:1.5 S/N L=3 T0,9,1e-3,-2.0 T0,9,1e-4,-2.0 T0,9,1e-5,-2.0 T0,9,1e-6,-2.0 T0,9,1e-7,-2.0 T0,9,1e-8,-2.0 T0,9,1e-9,-2.0 T0,9,1e-10,-2.0 T0,9,1e-11,-2.0 T0,9,1e-12,-2.0
tipn9	python run.py out.jsonl notch:0.5 S/N L=3 T0,9,1e-3,-2.0 T0,9,1e-4,-2.0 T0,9,1e-5,-2.0 T0,9,1e-6,-2.0 T0,9,1e-7,-2.0 T0,9,1e-8,-2.0 T0,9,1e-9,-2.0 T0,9,1e-10,-2.0 T0,9,1e-11,-2.0 T0,9,1e-12,-2.0
p_r0	python run.py out.jsonl disc:0.001 S/N eig=0 L=7 r0 r1 r2
p_r1	python run.py out.jsonl disc:0.001 S/N eig=0 L=7 r3 r4 r5
p_r2	python run.py out.jsonl disc:0.001 S/N eig=0 L=7 r6 r7 r8
p_r3	python run.py out.jsonl disc:0.001 S/N eig=0 L=7 r9 r10 r11
p_r4	python run.py out.jsonl disc:0.001 S/N eig=0 L=7 r12 r13 r14
p_r5	python run.py out.jsonl disc:0.001 S/N eig=0 L=7 r15 r16 r17
p_r6	python run.py out.jsonl disc:0.001 S/N eig=0 L=7 r18 r19 r20
p_r7	python run.py out.jsonl disc:0.001 S/N eig=0 L=7 r21 r22 r23
p_a0	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 V0,0,1e-9,0.443630 V0,0,1e-9,1.397052 V0,0,1e-9,0.359369
p_a1	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 V0,0,1e-9,0.345629 V0,0,1e-9,0.579348 V0,0,1e-9,0.415842
p_a2	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 V0,0,1e-9,1.018511 V0,0,1e-9,0.257659 V0,0,1e-9,1.327944
p_a3	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 V0,0,1e-9,1.275639 V0,0,1e-9,0.103873 V0,0,1e-9,0.841809
p_s0	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 0@0 1e-6@0 1e-5@0 1e-4@0
p_s1	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 3e-4@0 .001@0 .002@0 .003@0
p_s2	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 .005@0 .001@.001 .001@.01
p_c	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 V0,0,1e-6,0.7853981633974483 V0,0,1e-8,0.7853981633974483 V0,0,1e-10,0.7853981633974483 V0,0,1e-12,0.7853981633974483
p_d	python run.py out.jsonl disc:0.01 S/N eig=0 L=6 V0,0.01,1e-9,0.6 V0,0.01,1e-9,1.2 V0,0.01,1e-7,0.6 V0,0.01,1e-11,0.6
ell	python run.py out.jsonl ell:1e-2+ell:1e-3+ell:1e-4+ell:1e-5+ell:1e-6+ell:1e-7+ell:1e-8 S/L/N/E H:H:0 H:.3:0 .37:.3:0
film	python run.py out.jsonl film:1e-2+film:1e-3+film:1e-4+film:1e-5+film:1e-6+film:1e-7+film:1e-8 S/L/N/E .37:H:0 0:.3:0 C0.2,H,1e-3
slot	python run.py out.jsonl slot:1e-2:4.5+slot:1e-3:4.5+slot:1e-4:4.5+slot:1e-5:4.5+slot:1e-6:4.5+slot:1e-7:4.5+slot:1e-8:4.5 S/L/N/E 0:.2:0
v0	python run.py out.jsonl disc:0.01 S/M/L/N L=6 eig=0 V0.119992000159999,0.0111999600005337,1e-7,0.310 V-0.539271295188066,0.0342836019280339,1e-9,1.080 V0.955909239685476,0.086636299746238,1e-10,0.280 V-1.36786514121113,0.16800162996775,1e-11,1.050
v1	python run.py out.jsonl disc:0.01 S/M/L/N L=6 eig=0 V1.77312123996804,0.277981065246363,1e-7,0.250 V-2.16969259178977,0.416035926363794,1e-9,1.020 V2.555636790396,0.58149002068022,1e-10,0.220 V-2.92906348129744,0.773532954125491,1e-11,0.990
v2	python run.py out.jsonl disc:0.01 S/M/L/N L=6 eig=0 V3.28814362075124,0.991224100508878,1e-7,0.190 V-3.63111843441624,1.23349720870567,1e-9,0.960 V3.95630803182884,1.49916562515463,1e-10,0.160 V-4.26211963450565,1.78692810608658,1e-11,0.930
v3	python run.py out.jsonl disc:0.01 S/M/L/N L=6 eig=0 V4.54705537737166,2.09537519101569,1e-7,0.130 V-4.80971964530266,2.42299610627621,1e-9,0.900 V5.04882590884738,2.76818616479116,1e-10,0.100 V-5.26320302564809,3.1292546258288,1e-11,0.870
ed	python run.py out.jsonl disc:0.01 S/N/E L=6 eig=0 r3 r7 V0,0.01,1e-9,1.2
