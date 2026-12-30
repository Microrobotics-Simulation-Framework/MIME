r9scb-41-c	for d in .05 .025 .0125 ; do python flmrun.py march m-corner $d own=2 ; done
r9scb-41-d	for d in .05 .025 ; do python flmrun.py march m-corner $d own=2 H=.25 ; done
r9scb-41-o	for s in f-corner0 f-corner1 f-strand0 f-strand1 ; do python flmrun.py one $s own=2 ; done ; for s in f-wall-box f-wall-tilt ; do python flmrun.py one $s own=1 ; done
r9scb-41-g	for s in glide-box glide-box1 glide-box2 glide-nearbox glide-tiltbox ; do for d in .05 .025 ; do python flmrun.py march $s $d own=1 ; done ; done ; python flmrun.py march glide-box1 .0125 own=1
r9scb-41-h	for d in .05 .025 ; do python flmrun.py march glide-tiltbox $d own=2 ; done ; for s in glide-box1 glide-nearbox ; do python flmrun.py march $s .05 own=1 H=.25 ; done ; python flmrun.py march big-line .05 own=1
