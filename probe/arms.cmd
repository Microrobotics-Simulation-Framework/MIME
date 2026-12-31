d1	mkdir -p out; for e in 1e-8 1e-7 1e-6 1e-4; do python weakmany.py $e go.py strand H=.25 dt=.05 rho=640 out=h25_$e; done
d2	mkdir -p out; for e in old 1e-6 1e-5; do python weakmany.py $e go.py strand H=.125 dt=.05 rho=640 out=h12_$e; done
d3	mkdir -p out; for e in old 1e-5; do python weakmany.py $e go.py strand H=.25 dt=.05 rho=640 h0=.007 gt=9 gs=9 gr=12 out=h25p_$e; done
