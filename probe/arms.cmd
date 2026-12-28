lea	mkdir -p out && for r in 1000 100; do python box.py out/lea_${r}_e.json rho=$r x0=.85 dt=.0025 T=.6 d0=.0005 nl=120 nt=140 nyb=60 nyt=100; done
str	mkdir -p out && for r in 1000 100; do python box.py out/str_${r}_e.json rho=$r x0=1.6 dt=.0025 T=.6 d0=.0005 nl=120 nt=140 nyb=60 nyt=100; done
