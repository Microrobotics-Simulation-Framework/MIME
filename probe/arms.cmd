r9scb-27-a	cd fit && for s in m-pair m-thin ; do python fmref.py $s ../out/ref-$s-.0125.json dt=.0125 g_lay=.02 g_laywall=.05 ; done
r9scb-27-b	cd fit && for s in m-nip m-corner ; do python fmref.py $s ../out/ref-$s-.0125.json dt=.0125 g_lay=.02 g_laywall=.05 ; done
r9scb-27-c	cd fit && for s in m-pair m-thin ; do python fmref.py $s ../out/ref-$s-.00625.json dt=.00625 g_lay=.02 g_laywall=.05 ; done
r9scb-27-d	cd fit && for s in m-nip m-corner ; do python fmref.py $s ../out/ref-$s-.00625.json dt=.00625 g_lay=.02 g_laywall=.05 ; done
r9scb-27-m	for s in m-pair m-thin m-nip m-corner ; do for d in .05 .025 ; do python flmrun.py march $s $d ; done ; done ; for s in glide-disc glide-box glide-disc1 glide-box1 glide-nearbox glide-neardisc glide-tiltbox ; do for d in .05 .025 ; do python flmrun.py march $s $d ; done ; done ; for s in m-pair m-thin m-nip m-corner ; do python flmrun.py march $s .0125 ; done
r9scb-27-o	for s in pair0 pair1 corner0 corner1 strand0 strand1 wall-box wall-disc wall-tilt ; do python flmrun.py one f-$s ; done
