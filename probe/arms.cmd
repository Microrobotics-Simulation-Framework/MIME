r9scb-42-a	python fatk.py books m-corner T=.7 own=2 ; python fatk.py books m-corner T=.5 own=2 q=26 ; python fatk.py books m-corner T=.5 own=2 H=.25
r9scb-42-b	for s in glide-box1 glide-nearbox glide-tiltbox ; do python fatk.py books $s T=.7 own=1 ; done ; python fatk.py jump m-corner N=41 span=.02 H=.5 own=2 ; python fatk.py jump glide-nearbox N=41 span=.02 H=.5 own=1
r9scb-42-n	for d in .05 .025 ; do python flmrun.py march m-corner $d own=2 rho=1000 ; done ; for s in glide-box glide-box1 ; do for d in .05 .025 ; do python flmrun.py march $s $d own=1 rho=1000 ; done ; done
