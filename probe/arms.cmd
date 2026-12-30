r9flm-6-f5	mkdir -p out && python go.py boxfloor H=.5 lay=1.2 dt=.05 && python go.py boxfloor H=.5 lay=1.2 dt=.025 && python go.py boxfloor H=.5 lay=1.2 dt=.0125
r9flm-6-g5	mkdir -p out && python go.py glidebox H=.5 lay=1.2 dt=.05 && python go.py glidebox H=.5 lay=1.2 dt=.025 && python go.py spinbox H=.5 lay=1.2 dt=.05 && python go.py spinbox H=.5 lay=1.2 dt=.025
r9flm-6-f25	mkdir -p out && python go.py boxfloor H=.25 lay=.8 dt=.05 && python go.py boxfloor H=.25 lay=.8 dt=.025
r9flm-6-g25	mkdir -p out && python go.py glidebox H=.25 lay=.8 dt=.05 && python go.py spinbox H=.25 lay=.8 dt=.05
r9flm-6-tl	mkdir -p out && python go.py boxfloor tilt=.2 H=.5 lay=1.2 dt=.05 && python go.py boxfloor tilt=.2 H=.5 lay=1.2 dt=.025 && python go.py boxfloor tilt=.2 H=.5 lay=1.2 KF=20 gt=8 gs=8 dt=.05
r9flm-6-k5	mkdir -p out && python go.py corner H=.5 lay=1.2 KF=20 gt=8 gs=8 dt=.05 && python go.py corner H=.5 lay=1.2 KF=20 gt=8 gs=8 dt=.025
r9flm-6-kp	mkdir -p out && python go.py corner H=.5 lay=1.2 KF=30 gt=10 gs=10 dt=.05 && python go.py corner H=.5 lay=1.2 dt=.05
r9flm-6-s5	mkdir -p out && python go.py strip H=.5 lay=1.2 KF=20 gt=8 gs=8 dt=.05 && python go.py strip H=.5 lay=1.2 KF=20 gt=8 gs=8 dt=.025
r9flm-6-df	mkdir -p out && python go.py floor H=.5 dt=.05 && python go.py floor H=.5 dt=.025 && python go.py floor H=.25 dt=.025 && python go.py floor H=.5 gap=.002 dt=.05 && python go.py floor H=.5 gap=.002 dt=.025
