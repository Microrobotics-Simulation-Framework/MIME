d1	for dt in .05 .025 .0125; do python run9.py glide-disc FLAGSHIP dt=$dt; done; python run9.py glide-disc FLAGSHIP n=8; python run9.py glide-disc FLAGSHIP n=4; python run9.py glide-disc FLAGSHIP fault=1; for dt in .05 .025 .0125; do python run9.py free FLAGSHIP dt=$dt; done
d2	python run9.py glide-disc FLAGSHIP c=.5 dt=.025; python run9.py glide-disc FLAGSHIP c=.5 n=8; python run9.py free FLAGSHIP c=.5
d3	python run9.py glide-disc FLAGSHIP c=.5 dt=.0125
d4	for n in 2 4 6 8; do python run9.py sweep-disc-x FLAGSHIP old=1 n=$n; done
d5	python run9.py sweep-disc-x FLAGSHIP old=1 c=.5
d6	python run9.py sweep-disc-y FLAGSHIP old=1; python run9.py sweep-disc-x REST; python run9.py sweep-disc-y REST; python run9.py poses-disc FLAGSHIP; python run9.py poses-disc REST; python run9.py poses-disc HARD
d7	python run9.py sweep-disc-x REST c=.5; python run9.py poses-disc FLAGSHIP c=.5 n_=50
d8	for dt in .05 .025 .0125; do python run9.py spin-disc FLAGSHIP dt=$dt; done; python run9.py spin-disc FLAGSHIP c=.5; python run9.py spin-disc FLAGSHIP c=.5 dt=.025
h1	for dt in .05 .025 .0125; do python run9.py glide-disc HARD dt=$dt; done; python run9.py free HARD; python run9.py free HARD dt=.025; python run9.py sweep-disc-x HARD old=1
h2	python run9.py glide-disc HARD c=.5; python run9.py glide-disc HARD c=.5 dt=.025
b1	for dt in .05 .025 .0125; do python run9.py glide-box FLAGSHIP dt=$dt; done; for dt in .05 .025; do python run9.py spin-box FLAGSHIP dt=$dt; done; python run9.py poses-box FLAGSHIP n_=100
b2	python run9.py glide-box FLAGSHIP c=.5; python run9.py spin-box FLAGSHIP c=.5
b3	python run9.py sweep-box-x FLAGSHIP old=1; python run9.py sweep-box-t FLAGSHIP old=1
b4	python run9.py sweep-box-x FLAGSHIP old=1 c=.5
