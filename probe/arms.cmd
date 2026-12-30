r9rul-e1	mkdir -p out && python resid.py add asis run9.py glide-box FLAGSHIP cell=.25 dt=.05 gp=8
r9rul-e2	mkdir -p out && python resid.py add asis run9.py spin-box FLAGSHIP cell=.25 dt=.05 gp=8
r9rul-e3	mkdir -p out && python resid.py add asis long.py box .5 glide .05 3 0 100 0 gp=8
r9rul-e4	mkdir -p out && python run9.py spin-box FLAGSHIP cell=.25 dt=.05 tip=0 gp=8
r9rul-e5	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.5 dt=.05 tip=0 gp=8; python run9.py glide-box FLAGSHIP cell=.5 dt=.025 tip=0 gp=8
r9rul-e6	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.0125 tip=0 gp=8
