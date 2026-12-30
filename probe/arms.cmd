r9rul-h1	mkdir -p out && python resid.py add asis long.py disc .25 glide .05 3 0 100 0 gr=8 gt=8
r9rul-h2	mkdir -p out && python resid.py add asis long.py box .25 glide .05 1.6 0 100 0 gp=8
r9rul-h3	mkdir -p out && python resid.py add asis run9.py glide-box FLAGSHIP cell=.25 dt=.05 gp=12
r9rul-h4	mkdir -p out && python long.py box .25 glide .05 1.6 0 100 0 gp=12
r9rul-h5	mkdir -p out && python long.py disc .25 glide .05 3 0 100 0 gr=8 gt=8
