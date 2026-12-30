d1	for dt in .025 .0125; do python run9.py glide-disc FLAGSHIP dt=$dt; done; for n in 4 8; do python run9.py glide-disc FLAGSHIP n=$n; done; for dt in .05 .025 .0125; do python run9.py spin-disc FLAGSHIP dt=$dt; python run9.py free FLAGSHIP dt=$dt; done
d2	for dt in .05 .025 .0125; do python run9.py glide-disc FLAGSHIP c=.5 dt=$dt; done; python run9.py spin-disc FLAGSHIP c=.5; python run9.py free FLAGSHIP c=.5
d3	for n in 2 4 6 8; do python run9.py sweep-disc-x FLAGSHIP old=1 n=$n; done; for p in REST FLAGSHIP HARD; do python run9.py poses-disc $p; done
d4	python run9.py sweep-disc-x FLAGSHIP old=1 c=.5; python run9.py sweep-disc-x REST; python run9.py sweep-disc-x REST c=.5
d5	for dt in .05 .025 .0125; do python run9.py glide-disc HARD dt=$dt; python run9.py spin-disc HARD dt=$dt; done; python run9.py sweep-disc-x HARD old=1; python run9.py free HARD
d6	for dt in .05 .025; do python run9.py glide-disc HARD dt=$dt c=.5; done
b1	for dt in .025 .0125; do python run9.py glide-box FLAGSHIP dt=$dt; done; for dt in .05 .025 .0125; do python run9.py spin-box FLAGSHIP dt=$dt; done
b2	python run9.py glide-box FLAGSHIP c=.5 dt=.025
b3	python run9.py spin-box FLAGSHIP c=.5; python run9.py spin-box FLAGSHIP c=.5 dt=.025
b4	python run9.py sweep-box-x FLAGSHIP old=1; python run9.py sweep-box-t FLAGSHIP old=1
b5	python run9.py sweep-box-x FLAGSHIP old=1 c=.5
b6	python run9.py sweep-box-t FLAGSHIP old=1 c=.5
b7	python run9.py sweep-box-x REST; python run9.py sweep-box-t REST; python run9.py sweep-box-x REST c=.5
b8	for dt in .05 .025; do python run9.py glide-box HARD dt=$dt; python run9.py spin-box HARD dt=$dt; done; python run9.py sweep-box-x HARD old=1
b9	python run9.py poses-box FLAGSHIP; python run9.py poses-box REST; python run9.py glide-box FLAGSHIP first=.0025; python run9.py spin-box FLAGSHIP first=.0025; python run9.py glide-box FLAGSHIP n=8
