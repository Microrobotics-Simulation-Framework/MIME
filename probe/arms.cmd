q1	python own.py out.jsonl motions tip,which=corner,s=1e-5 tip,which=corner,s=1e-6 tip,which=corner,s=1e-7 tip,which=corner,s=1e-8 tip,which=corner,s=1e-9 tip,which=corner,s=1e-10 tip,which=corner,s=1e-11 tip,which=corner,s=1e-12
q2	python own.py out.jsonl motions tip,which=notch27,s=1e-5 tip,which=notch27,s=1e-6 tip,which=notch27,s=1e-7 tip,which=notch27,s=1e-8 tip,which=notch27,s=1e-9 tip,which=notch27,s=1e-10 tip,which=notch27,s=1e-11 tip,which=notch27,s=1e-12
q3	python own.py out.jsonl motions tip,which=notch9,s=1e-5 tip,which=notch9,s=1e-6 tip,which=notch9,s=1e-7 tip,which=notch9,s=1e-8 tip,which=notch9,s=1e-9 tip,which=notch9,s=1e-10 tip,which=notch9,s=1e-11 tip,which=notch9,s=1e-12
q4	python own.py out.jsonl motions tip,which=notch27,s=1e-6,levels=3 tip,which=notch27,s=1e-9,levels=3 tip,which=notch27,s=1e-12,levels=3 tip,which=notch9,s=1e-6,levels=3
q5	python own.py out.jsonl motions tip,which=notch9,s=1e-9,levels=3 tip,which=notch9,s=1e-12,levels=3 tip,which=corner,s=1e-6,levels=3 tip,which=corner,s=1e-9,levels=3
g1	python own.py out.jsonl motions pose,gap=.03,pose=r11 pose,gap=.01,pose=r5 pose,gap=.001,pose=r3
g3	python own.py out.jsonl motions pose,gap=.03,pose=r11,levels=3 pose,gap=.01,pose=r5,levels=3 pose,gap=.001,pose=r3,levels=3
gd	python own.py out.jsonl motions pose,gap=.001,pose=r3,levels=4 pose,gap=.001,pose=r3,levels=5 pose,gap=.001,pose=r3,levels=6 pose,gap=.001,pose=r3,levels=8
go	python own.py out.jsonl motions pose,gap=.001,pose=r0,levels=4 pose,gap=.001,pose=r0,levels=6 pose,gap=.001,pose=r0,levels=8
s1	python own.py out.jsonl motions strip,s=1e-2 strip,s=1e-4 strip,s=1e-6 strip,s=1e-8
s3	python own.py out.jsonl motions strip,s=1e-4,levels=3 strip,s=1e-12,levels=3
x1	python own.py out.jsonl motions pose,gap=.001,pose=r0 pose,gap=.001,pose=r1 pose,gap=.001,pose=r2 pose,gap=.001,pose=r4 pose,gap=.001,pose=r5 pose,gap=.01,pose=r0 pose,gap=.01,pose=r3
k1	python own.py out.jsonl motions stiff,factor=1e3,where=near stiff,factor=1e6,where=near stiff,factor=1e-3,where=near stiff,factor=1e6,where=far
k3	python own.py out.jsonl motions stiff,factor=1e6,where=near,levels=3 stiff,factor=1e-3,where=near,levels=3
v1	python own.py out.jsonl motions vertex,s=-1e-8,phi=.4,angle=.6 vertex,s=1e-8,phi=1.7,angle=.2 vertex,s=-1e-8,phi=1.7,angle=.2 vertex,s=-1e-8,phi=2.9,angle=1.1
v2	python own.py out.jsonl motions vertex,s=1e-8,phi=.4,angle=.6 vertex,s=1e-8,phi=2.9,angle=1.1 kmax=400
v3	python own.py out.jsonl motions vertex,s=1e-8,phi=.4,angle=.6,levels=3 vertex,s=-1e-8,phi=.4,angle=.6,levels=3 vertex,s=0,phi=.4,angle=.6
l1	python own.py out.jsonl motions line,delta=0 line,delta=.02 line,delta=-.02 line,delta=.001 line,delta=0,body=disc:0.01
l3	python own.py out.jsonl motions line,delta=0,levels=3 line,delta=.001,levels=3 line,delta=-.001,levels=3 line,delta=0,body=disc:0.01,levels=3
r1	python own.py out.jsonl random pose,gap=.1,pose=r2 pose,gap=.001,pose=r3 strip,s=1e-8 pose,gap=.01,pose=r5,levels=3
p1	python own.py out.jsonl piece pose,gap=.1,pose=r2 pose,gap=.001,pose=r3 strip,s=1e-8 pose,gap=.01,pose=r5,levels=3
w1	python own.py out.jsonl worst pose,gap=.1,pose=r2 pose,gap=.001,pose=r3 strip,s=1e-8 pose,gap=.01,pose=r5,levels=3
f1	python faults.py out.jsonl pose,gap=.1,pose=r2 pose,gap=.03,pose=r11 pose,gap=.01,pose=r5 pose,gap=.001,pose=r3 strip,s=1e-4 tip,which=corner,s=1e-9 stiff,factor=1e6,where=far
f3	python faults.py out.jsonl pose,gap=.1,pose=r2,levels=3 pose,gap=.03,pose=r11,levels=3 pose,gap=.001,pose=r3,levels=5
s2p	python own.py out.jsonl motions strip,s=1e-10,loop=proj strip,s=1e-12,loop=proj strip,s=1e-8,loop=proj
v1p	python own.py out.jsonl motions vertex,s=1e-8,phi=.4,angle=.6,loop=proj vertex,s=1e-8,phi=2.9,angle=1.1,loop=proj
s2	python own.py out.jsonl motions strip,s=1e-10 kmax=600
s2b	python own.py out.jsonl motions strip,s=1e-12 kmax=600
b1	python own.py out.jsonl motions thin,width=.1 thin,width=.01
b3	python own.py out.jsonl motions thin,width=.01,levels=3
