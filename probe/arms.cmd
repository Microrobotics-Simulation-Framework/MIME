r7mov-u1	python run.py rest pair u1.npz gap=.1 dir=.3,.5,.81
r7mov-u2	python run.py rest screw u2.npz angle=13 nt=96
r7mov-u3	python run.py rest screw u3.npz angle=13 nt=128
r7mov-u4	python run.py rest screw u4.npz angle=13 nt=128 n=4
r7mov-u5	python run.py rest screw u5.npz angle=13 nt=64 n=4
r7mov-u6	python run.py march pair u6.npz rho=100 dt=.05 speed=.5 gap=.9 dir=.3,.5,.81 steps=2 again=0
r7mov-u7	python run.py march screw u7.npz rho=10 dt=.05 angle=13 nt=128 steps=2 again=0
