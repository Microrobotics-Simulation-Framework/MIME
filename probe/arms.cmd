r9rul-d5	mkdir -p out && python resid.py rule asis run9.py glide-disc FLAGSHIP cell=.5 dt=.05 tip=0; python resid.py rule asis run9.py glide-disc FLAGSHIP cell=.5 dt=.025 tip=0; python resid.py rule asis run9.py glide-disc FLAGSHIP cell=.5 dt=.0125 tip=0
r9rul-d25	mkdir -p out && python resid.py rule asis run9.py glide-disc FLAGSHIP cell=.25 dt=.05 tip=0; python resid.py rule asis run9.py glide-disc FLAGSHIP cell=.25 dt=.025 tip=0
r9rul-g5	mkdir -p out && python resid.py rule asis run9.py glide-box FLAGSHIP cell=.5 dt=.05 tip=0; python resid.py rule asis run9.py glide-box FLAGSHIP cell=.5 dt=.025 tip=0
r9rul-g25	mkdir -p out && python resid.py rule asis run9.py glide-box FLAGSHIP cell=.25 dt=.05 tip=0; python resid.py rule asis run9.py glide-box FLAGSHIP cell=.25 dt=.025 tip=0
r9rul-s5	mkdir -p out && python resid.py rule asis run9.py spin-box FLAGSHIP cell=.5 dt=.05 tip=0; python resid.py rule asis run9.py spin-box FLAGSHIP cell=.5 dt=.025 tip=0
r9rul-s25	mkdir -p out && python resid.py rule asis run9.py spin-box FLAGSHIP cell=.25 dt=.05 tip=0; python resid.py rule asis run9.py spin-box FLAGSHIP cell=.25 dt=.025 tip=0
r9rul-l1	mkdir -p out && python resid.py rule asis long.py box .5 glide .05 3 0 100; python resid.py rule asis long.py disc .25 glide .05 3 0 100
r9rul-l2	mkdir -p out && python resid.py rule asis long.py box .25 glide .05 1.6 0 100
r9rul-f1	mkdir -p out && python run9.py glide-disc FLAGSHIP cell=.5 dt=.05 tip=0 fault=nosize; python run9.py spin-box FLAGSHIP cell=.5 dt=.05 tip=0 fault=noturn; python run9.py glide-disc FLAGSHIP cell=.5 dt=.05 tip=0 fault=skew T=.6
r9rul-b2	mkdir -p out && python resid.py add asis run9.py spin-box FLAGSHIP cell=.25 dt=.05
r9rul-b6	mkdir -p out && python resid.py add full long.py box .5 glide .05 3 0 100; python resid.py add asis long.py disc .25 glide .05 1 0 100
