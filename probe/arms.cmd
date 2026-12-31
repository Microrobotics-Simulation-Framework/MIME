h1	for e in old 1e-5; do python weak.py $e keep run9.py glide-box HARD cell=0.25 dt=0.05; done; python weak.py 1e-5 keep run9.py glide-box HARD cell=0.25 dt=0.025
h2	for e in old 1e-5; do python weak.py $e keep run9.py spin-box HARD cell=0.25 dt=0.05; done; python weak.py 1e-5 keep run9.py spin-box HARD cell=0.25 dt=0.025
h3	python weak.py 1e-5 keep run9.py glide-box FLAGSHIP cell=0.25 dt=0.0125; python weak.py 1e-5 keep run9.py spin-box FLAGSHIP cell=0.25 dt=0.0125
e1	for l in 12,9 12,9.5; do for e in 0 1e-6 1e-5; do LL=$l python weak.py $e keep long.py box .5 glide .05 1.5 .5 100; done; done
e2	for e in 1e-6 1e-5 1e-4; do LL=12,9.5 python weak.py $e keep long.py box .25 both .05 1 .5 100; done
e3	LL=8,6 python weak.py 1e-6 keep long.py box .125 glide .05 .75 .5 100
