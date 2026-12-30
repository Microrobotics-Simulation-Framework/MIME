r9scb-36-q	for d in .05 .025 ; do python flmrun.py march m-corner $d q=18 ; python flmrun.py march m-corner $d hc=.03 ; done ; python fatk.py books m-corner q=26 T=.35
r9scb-36-r	for d in .05 .025 ; do python flmrun.py march m-corner $d q=18 hc=.03 ; done ; python flmrun.py march m-corner .05 q=30 ; for d in .05 .025 ; do python flmrun.py march glide-box1 $d q=14 ; done
