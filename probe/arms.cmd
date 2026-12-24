c0	python score.py out.jsonl ctl motions pose,gap=.1,pose=s0
c1	python score.py out.jsonl ctl motions thin,width=.1,tilt=0.679947,pose=s0
c2	python score.py out.jsonl ctl motions pose,gap=.001,pose=s8,levels=5
c3	python score.py out.jsonl ctl motions pose,gap=.001,pose=s3
c4	python score.py out.jsonl ctl motions pose,gap=.1,pose=s4,levels=3
c5	python score.py out.jsonl ctl motions stiff,factor=1e3,where=near,gap=.01,pose=s19,levels=3
c6	python score.py out.jsonl ctl motions stiff,factor=1e6,where=far,gap=.01,pose=s18
c7	python score.py out.jsonl ctl motions pose,gap=.001,pose=s7,levels=3
d0	python score.py out.jsonl run motions pose,gap=.001,pose=s0,levels=2
d1	python score.py out.jsonl run motions pose,gap=.001,pose=s0,levels=5
d2	python score.py out.jsonl run motions pose,gap=.001,pose=s0,levels=7
d3	python score.py out.jsonl run motions pose,gap=.001,pose=s12,levels=2
d4	python score.py out.jsonl run motions pose,gap=.001,pose=s12,levels=5
d5	python score.py out.jsonl run motions pose,gap=.001,pose=s12,levels=7
d6	python score.py out.jsonl run motions pose,gap=.001,pose=s0,levels=4
d7	python score.py out.jsonl run motions pose,gap=.001,pose=s0,levels=6
d8	python score.py out.jsonl run motions pose,gap=.001,pose=s0,levels=8
d9	python score.py out.jsonl run motions pose,gap=.001,pose=s12,levels=4
d10	python score.py out.jsonl run motions pose,gap=.001,pose=s12,levels=6
d11	python score.py out.jsonl run motions pose,gap=.001,pose=s12,levels=8
k0	python score.py out.jsonl run motions stiff,factor=1e3,where=far,gap=.1,pose=s18 stiff,factor=1e6,where=far,gap=.01,pose=s22 stiff,factor=1e6,where=near,gap=.03,pose=s19,levels=3
k1	python score.py out.jsonl run motions stiff,factor=1e-3,where=far,gap=.01,pose=s20 stiff,factor=1e6,where=far,gap=.01,pose=s22,levels=3 stiff,factor=1e3,where=near,gap=.001,pose=s21,levels=3
k2	python score.py out.jsonl run motions stiff,factor=1e3,where=far,gap=.1,pose=s18,levels=3 stiff,factor=1e6,where=near,gap=.03,pose=s19 stiff,factor=1e-3,where=near,gap=.001,pose=s23
k3	python score.py out.jsonl run motions stiff,factor=1e-3,where=far,gap=.01,pose=s20,levels=3 stiff,factor=1e3,where=near,gap=.001,pose=s21 stiff,factor=1e-3,where=near,gap=.001,pose=s23,levels=3
v0	python score.py out.jsonl run motions vertex,s=1e-8,phi=1.096800,angle=0.979063,gap=.1 vertex,s=-1e-8,phi=0.865971,angle=1.061032,gap=.1 vertex,s=0,phi=0.768234,angle=1.076729,gap=.01,levels=3
v1	python score.py out.jsonl run motions vertex,s=-1e-8,phi=0.438304,angle=1.123060,gap=.03 vertex,s=0,phi=2.962116,angle=1.325199,gap=.01 vertex,s=1e-8,phi=0.865971,angle=1.061032,gap=.1,levels=3
v2	python score.py out.jsonl run motions vertex,s=0,phi=0.768234,angle=1.076729,gap=.01 vertex,s=1e-8,phi=0.438304,angle=1.123060,gap=.03,levels=3 vertex,s=-1e-8,phi=2.962116,angle=1.325199,gap=.01,levels=3
v3	python score.py out.jsonl run motions vertex,s=1e-8,phi=0.865971,angle=1.061032,gap=.1 vertex,s=-1e-8,phi=0.768234,angle=1.076729,gap=.01,levels=3 vertex,s=1e-8,phi=0.438304,angle=1.123060,gap=.03
v4	python score.py out.jsonl run motions vertex,s=-1e-8,phi=2.962116,angle=1.325199,gap=.01 vertex,s=0,phi=0.037798,angle=1.073450,gap=.001,levels=3 vertex,s=-1e-8,phi=0.768234,angle=1.076729,gap=.01
v5	python score.py out.jsonl run motions vertex,s=0,phi=1.096800,angle=0.979063,gap=.1,levels=3 vertex,s=1e-8,phi=2.962116,angle=1.325199,gap=.01,levels=3 vertex,s=0,phi=0.037798,angle=1.073450,gap=.001
v6	python score.py out.jsonl run motions vertex,s=1e-8,phi=0.768234,angle=1.076729,gap=.01,levels=3 vertex,s=0,phi=1.096800,angle=0.979063,gap=.1 vertex,s=1e-8,phi=2.962116,angle=1.325199,gap=.01
v7	python score.py out.jsonl run motions vertex,s=-1e-8,phi=0.037798,angle=1.073450,gap=.001,levels=3 vertex,s=1e-8,phi=0.768234,angle=1.076729,gap=.01 vertex,s=-1e-8,phi=1.096800,angle=0.979063,gap=.1,levels=3
v8	python score.py out.jsonl run motions vertex,s=0,phi=0.865971,angle=1.061032,gap=.1,levels=3 vertex,s=-1e-8,phi=0.037798,angle=1.073450,gap=.001 vertex,s=0,phi=0.438304,angle=1.123060,gap=.03,levels=3
v9	python score.py out.jsonl run motions vertex,s=-1e-8,phi=1.096800,angle=0.979063,gap=.1 vertex,s=0,phi=0.865971,angle=1.061032,gap=.1 vertex,s=1e-8,phi=0.037798,angle=1.073450,gap=.001,levels=3
v10	python score.py out.jsonl run motions vertex,s=0,phi=0.438304,angle=1.123060,gap=.03 vertex,s=1e-8,phi=1.096800,angle=0.979063,gap=.1,levels=3 vertex,s=-1e-8,phi=0.865971,angle=1.061032,gap=.1,levels=3
v11	python score.py out.jsonl run motions vertex,s=1e-8,phi=0.037798,angle=1.073450,gap=.001 vertex,s=-1e-8,phi=0.438304,angle=1.123060,gap=.03,levels=3 vertex,s=0,phi=2.962116,angle=1.325199,gap=.01,levels=3
t0	python score.py out.jsonl run motions tip,which=corner,s=1e-9 tip,which=notch9,s=1e-9 tip,which=notch27,s=1e-9,levels=3
t1	python score.py out.jsonl run motions tip,which=notch27,s=1e-6 tip,which=corner,s=1e-6,levels=3 tip,which=notch9,s=1e-6,levels=3
t2	python score.py out.jsonl run motions tip,which=notch27,s=1e-12 tip,which=corner,s=1e-12,levels=3 tip,which=notch9,s=1e-12,levels=3
q0	python score.py out.jsonl run motions pose,gap=.1,pose=s0,levels=3 pose,gap=.03,pose=s6,levels=3 pose,gap=.01,pose=s0,levels=3 pose,gap=.001,pose=s6,levels=3
q1	python score.py out.jsonl run motions pose,gap=.1,pose=s12,levels=3 pose,gap=.03,pose=s7,levels=3 pose,gap=.01,pose=s12,levels=3 pose,gap=.001,pose=s7,levels=3
q2	python score.py out.jsonl run motions pose,gap=.1,pose=s1,levels=3 pose,gap=.03,pose=s8,levels=3 pose,gap=.01,pose=s1,levels=3 pose,gap=.001,pose=s8,levels=3
q3	python score.py out.jsonl run motions pose,gap=.1,pose=s13,levels=3 pose,gap=.03,pose=s9,levels=3 pose,gap=.01,pose=s13,levels=3 pose,gap=.001,pose=s9,levels=3
q4	python score.py out.jsonl run motions pose,gap=.1,pose=s2,levels=3 pose,gap=.03,pose=s10,levels=3 pose,gap=.01,pose=s2,levels=3 pose,gap=.001,pose=s10,levels=3
q5	python score.py out.jsonl run motions pose,gap=.1,pose=s14,levels=3 pose,gap=.03,pose=s11,levels=3 pose,gap=.01,pose=s14,levels=3 pose,gap=.001,pose=s11,levels=3
q6	python score.py out.jsonl run motions pose,gap=.1,pose=s3,levels=3 pose,gap=.03,pose=s0,levels=3 pose,gap=.01,pose=s3,levels=3 pose,gap=.001,pose=s0,levels=3
q7	python score.py out.jsonl run motions pose,gap=.1,pose=s15,levels=3 pose,gap=.03,pose=s12,levels=3 pose,gap=.01,pose=s15,levels=3 pose,gap=.001,pose=s12,levels=3
q8	python score.py out.jsonl run motions pose,gap=.1,pose=s4,levels=3 pose,gap=.03,pose=s1,levels=3 pose,gap=.01,pose=s4,levels=3 pose,gap=.001,pose=s1,levels=3
q9	python score.py out.jsonl run motions pose,gap=.1,pose=s16,levels=3 pose,gap=.03,pose=s13,levels=3 pose,gap=.01,pose=s16,levels=3 pose,gap=.001,pose=s13,levels=3
q10	python score.py out.jsonl run motions pose,gap=.1,pose=s5,levels=3 pose,gap=.03,pose=s2,levels=3 pose,gap=.01,pose=s5,levels=3 pose,gap=.001,pose=s2,levels=3
q11	python score.py out.jsonl run motions pose,gap=.1,pose=s17,levels=3 pose,gap=.03,pose=s14,levels=3 pose,gap=.01,pose=s17,levels=3 pose,gap=.001,pose=s14,levels=3
q12	python score.py out.jsonl run motions pose,gap=.1,pose=s6,levels=3 pose,gap=.03,pose=s3,levels=3 pose,gap=.01,pose=s6,levels=3 pose,gap=.001,pose=s3,levels=3
q13	python score.py out.jsonl run motions pose,gap=.1,pose=s7,levels=3 pose,gap=.03,pose=s15,levels=3 pose,gap=.01,pose=s7,levels=3 pose,gap=.001,pose=s15,levels=3
q14	python score.py out.jsonl run motions pose,gap=.1,pose=s8,levels=3 pose,gap=.03,pose=s4,levels=3 pose,gap=.01,pose=s8,levels=3 pose,gap=.001,pose=s4,levels=3
q15	python score.py out.jsonl run motions pose,gap=.1,pose=s9,levels=3 pose,gap=.03,pose=s16,levels=3 pose,gap=.01,pose=s9,levels=3 pose,gap=.001,pose=s16,levels=3
q16	python score.py out.jsonl run motions pose,gap=.1,pose=s10,levels=3 pose,gap=.03,pose=s5,levels=3 pose,gap=.01,pose=s10,levels=3 pose,gap=.001,pose=s5,levels=3
q17	python score.py out.jsonl run motions pose,gap=.1,pose=s11,levels=3 pose,gap=.03,pose=s17,levels=3 pose,gap=.01,pose=s11,levels=3 pose,gap=.001,pose=s17,levels=3
