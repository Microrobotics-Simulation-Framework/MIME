r9rul-c1	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.05 tip=0 old=all
r9rul-c2	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.025 tip=0 old=all
r9rul-c3	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.0125 tip=0 old=all
r9rul-c4	mkdir -p out && python long.py box .25 glide .05 1.6 0 100 0 old=all
r9rul-c5	mkdir -p out && python long.py box .25 glide .05 1.6 0 100 .3 old=all
r9rul-c6	mkdir -p out && python long.py box .5 glide .05 3 0 100 0 old=all
r9rul-c7	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.5 dt=.05 tip=0 old=all; python run9.py glide-box FLAGSHIP cell=.5 dt=.025 tip=0 old=all
r9rul-c8	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.025 tip=0 gp=8
r9rul-c9	mkdir -p out && python long.py box .25 glide .05 1.6 0 100 0 gp=8
r9rul-ca	mkdir -p out && python run9.py glide-box FLAGSHIP cell=.25 dt=.05 tip=0 gp=8 old=all
