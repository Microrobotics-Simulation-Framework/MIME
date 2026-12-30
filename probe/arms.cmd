r9scb-5-a	for p in FLAGSHIP REST ; do for f in 1 .7 ; do python -W ignore ref2.py $p $f pair0 pair1 corner0 corner1 strand0 strand1 wall-box wall-disc wall-tilt ; done ; done
