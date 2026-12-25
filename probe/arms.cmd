ref2	python arms.py out.json ref F=10,30,100
dd_c0	python arms.py out.json cells kind=dd F=0.01,0.1,1 n=20,8,4,2,1,0.5,0.2 shape=true,poly
dd_f0	python arms.py out.json cells kind=dd F=0.01,0.1,1 n=80,40 shape=true
dd_c1	python arms.py out.json cells kind=dd F=3,10 n=20,8,4,2,1,0.5,0.2 shape=true,poly
dd_f1	python arms.py out.json cells kind=dd F=3,10 n=80,40 shape=true
dd_c2	python arms.py out.json cells kind=dd F=30,100 n=20,8,4,2,1,0.5,0.2 shape=true,poly
dd_f2	python arms.py out.json cells kind=dd F=30,100 n=80,40 shape=true
df_c0	python arms.py out.json cells kind=df F=0.01,0.1,1 n=20,8,4,2,1,0.5,0.2 shape=true,poly
df_f0	python arms.py out.json cells kind=df F=0.01,0.1,1 n=80,40 shape=true
df_c1	python arms.py out.json cells kind=df F=3,10 n=20,8,4,2,1,0.5,0.2 shape=true,poly
df_f1	python arms.py out.json cells kind=df F=3,10 n=80,40 shape=true
df_c2	python arms.py out.json cells kind=df F=30,100 n=20,8,4,2,1,0.5,0.2 shape=true,poly
df_f2	python arms.py out.json cells kind=df F=30,100 n=80,40 shape=true
cf_c0	python arms.py out.json cells kind=cf F=0.01,0.1,1 n=20,8,4,2,1,0.5,0.2 shape=true,poly
cf_f0	python arms.py out.json cells kind=cf F=0.01,0.1,1 n=80,40 shape=true
cf_c1	python arms.py out.json cells kind=cf F=3,10 n=20,8,4,2,1,0.5,0.2 shape=true,poly
cf_f1	python arms.py out.json cells kind=cf F=3,10 n=80,40 shape=true
cf_c2	python arms.py out.json cells kind=cf F=30,100 n=20,8,4,2,1,0.5,0.2 shape=true,poly
cf_f2	python arms.py out.json cells kind=cf F=30,100 n=80,40 shape=true
f32_0	python arms.py out.json f32 F=0.01,1 n=20 eps=1e-2,1e-4,1e-6,3.74e-8,1e-10
f32r_0	python arms.py out.json f32 F=0.01,1 n=20 eps=0 E0=1e2,1e4,1e6,2.67e7,1e10
f32s_0	python arms.py out.json f32 F=0.01,1 n=20 eps=3.74e-8 sfac=0.01
f32_1	python arms.py out.json f32 F=10 n=20 eps=1e-2,1e-4,1e-6,3.74e-8,1e-10
f32r_1	python arms.py out.json f32 F=10 n=20 eps=0 E0=1e2,1e4,1e6,2.67e7,1e10
f32s_1	python arms.py out.json f32 F=10 n=20 eps=3.74e-8 sfac=0.01
f32_2	python arms.py out.json f32 F=100 n=20 eps=1e-2,1e-4,1e-6,3.74e-8,1e-10
f32r_2	python arms.py out.json f32 F=100 n=20 eps=0 E0=1e2,1e4,1e6,2.67e7,1e10
f32s_2	python arms.py out.json f32 F=100 n=20 eps=3.74e-8 sfac=0.01
cyc_80	python arms.py out.json cycle F=100 n=20 N=80 eps=3.74e-8,0
mk_dd	python arms.py out.json mark kind=dd F=0.01,0.03,0.1,0.3,1,3,10,30,100
mk_df	python arms.py out.json mark kind=df F=0.01,0.03,0.1,0.3,1,3,10,30,100
mk_cf	python arms.py out.json mark kind=cf F=0.01,0.03,0.1,0.3,1,3,10,30,100
law	python arms.py out.json law F=1,3,10,30,100
dd_r	python arms.py out.json cells kind=dd F=0.01,0.1,1,3,10,30,100 n=40 shape=true eps=0
dd_sub	python arms.py out.json sub kind=dd F=0.1,1,10,30,100 n=20,8,4,2,1,0.5,0.2
df_r	python arms.py out.json cells kind=df F=0.01,0.1,1,3,10,30,100 n=40 shape=true eps=0
df_sub	python arms.py out.json sub kind=df F=0.1,1,10,30,100 n=20,8,4,2,1,0.5,0.2
cf_r	python arms.py out.json cells kind=cf F=0.01,0.1,1,3,10,30,100 n=40 shape=true eps=0
cf_sub	python arms.py out.json sub kind=cf F=0.1,1,10,30,100 n=20,8,4,2,1,0.5,0.2
