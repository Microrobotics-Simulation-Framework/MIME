disca	python weak.py old keep long.py disc 0.25 glide .05 1.5 .5 100; python weak.py 0 keep long.py disc 0.25 glide .05 1.5 .5 100; python weak.py 1e-8 keep long.py disc 0.25 glide .05 1.5 .5 100; python weak.py 1e-6 keep long.py disc 0.25 glide .05 1.5 .5 100; python weak.py 1e-5 keep long.py disc 0.25 glide .05 1.5 .5 100
discb	python weak.py 1e-4 keep long.py disc 0.25 glide .05 1.5 .5 100; python weak.py 1e-3 keep long.py disc 0.25 glide .05 1.5 .5 100; python weak.py 1e-2 keep long.py disc 0.25 glide .05 1.5 .5 100; python weak.py 1e-5 forget long.py disc 0.25 glide .05 1.5 .5 100; python weak.py 1e-3 forget long.py disc 0.25 glide .05 1.5 .5 100
ga	python weak.py old keep run9.py glide-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-8 keep run9.py glide-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-6 keep run9.py glide-box FLAGSHIP cell=0.25 dt=0.05
gb	python weak.py 1e-5 keep run9.py glide-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-4 keep run9.py glide-box FLAGSHIP cell=0.25 dt=0.05
gc	python weak.py 1e-3 keep run9.py glide-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-2 keep run9.py glide-box FLAGSHIP cell=0.25 dt=0.05
gd	python weak.py 1e-5 forget run9.py glide-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-3 forget run9.py glide-box FLAGSHIP cell=0.25 dt=0.05
sa	python weak.py old keep run9.py spin-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-8 keep run9.py spin-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-6 keep run9.py spin-box FLAGSHIP cell=0.25 dt=0.05
sb	python weak.py 1e-5 keep run9.py spin-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-4 keep run9.py spin-box FLAGSHIP cell=0.25 dt=0.05
sc	python weak.py 1e-3 keep run9.py spin-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-2 keep run9.py spin-box FLAGSHIP cell=0.25 dt=0.05
sd	python weak.py 1e-5 forget run9.py spin-box FLAGSHIP cell=0.25 dt=0.05; python weak.py 1e-3 forget run9.py spin-box FLAGSHIP cell=0.25 dt=0.05
linea	python weak.py 0 keep long.py box 0.5 glide .05 3 .5 100; python weak.py 1e-8 keep long.py box 0.5 glide .05 3 .5 100; python weak.py 1e-5 keep long.py box 0.5 glide .05 3 .5 100
lineb	python weak.py 1e-4 keep long.py box 0.5 glide .05 3 .5 100; python weak.py 1e-3 keep long.py box 0.5 glide .05 3 .5 100; python weak.py 1e-5 forget long.py box 0.5 glide .05 3 .5 100
