s1	mkdir -p out; for e in old 0 1e-7 1e-5 1e-4 1e-3; do python weakmany.py $e go.py strand H=.25 dt=.05 out=s01_$e; done
s2	mkdir -p out; for e in old 1e-7 1e-5 1e-4; do python weakmany.py $e go.py strand H=.25 gap=.001 dt=.05 out=s001_$e; done; for e in old 1e-5; do python weakmany.py $e go.py strand H=.25 gap=.001 dt=.0125 out=s001q_$e; done
s3	mkdir -p out; for e in old 1e-5; do python weakmany.py $e go.py strand H=.125 dt=.05 out=s01f_$e; python weakmany.py $e go.py strand H=.25 dt=.05 rho=640 out=s01h_$e; done
p1	mkdir -p out; for e in old 1e-5; do python weakmany.py $e go.py pair H=.5 dt=.05 out=pair_$e; python weakmany.py $e go.py three H=.25 gap=.001 dt=.05 out=three_$e; done
b1	mkdir -p out; for e in old 1e-6 1e-5; do python weakmany.py $e go.py boxfloor H=.5 lay=1.2 dt=.05 tilt=.2 out=tilt_$e; python weakmany.py $e go.py corner H=.5 lay=1.2 dt=.05 gt=10 gs=8 FAN=20 KF=20 out=corner_$e; done
j1	for e in old 1e-5; do python weakmany.py $e props.py strand 1280 what=jg; python weakmany.py $e props.py pair 2000 H=.5 what=jg; python weakmany.py $e props.py strand 0 what=jgc; done
