a	python det.py glide-boxH .25 .05 T=.6 stop=1e6; python det.py spin-boxH .25 .05 T=.6 stop=1e6
b	python det.py glide-boxH .25 .05 T=.6 weak=1e-5 stop=1e6; python det.py spin-boxH .25 .05 T=.6 weak=1e-5 stop=1e6
c	python det.py glide-boxH .25 .025 T=.6 weak=1e-5 stop=1e6; python det.py spin-boxH .25 .025 T=.6 weak=1e-5 stop=1e6
d	python det.py glide-boxH .5 .05 T=.6 weak=4e-5 stop=1e6; python det.py spin-boxH .5 .05 T=.6 weak=4e-5 stop=1e6; python det.py glide-boxH .5 .025 T=.6 weak=4e-5 stop=1e6; python det.py spin-boxH .5 .025 T=.6 weak=4e-5 stop=1e6
e	python det.py glide-boxH .25 .05 T=.6 weak=1e-5 gp=8 stop=1e6; python det.py spin-boxH .25 .05 T=.6 weak=1e-5 gp=8 stop=1e6
