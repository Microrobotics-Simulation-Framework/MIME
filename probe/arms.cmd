b	for r in 1 100 1e4 1e6; do for s in "2 .45" "1.4 .3"; do python -W ignore refr.py round-$r-1-1-0-0-0 th 3 $s; done; done
c	for r in 100 1e4 1e6; do for s in "2 .25" "1.6 .18"; do python -W ignore refr.py round-$r-.3-.3-3-0-0 th 3 $s; done; done
t	for r in 1 100 1e4 1e6; do for s in "2 .25" "1.6 .18"; do python -W ignore refr.py round-$r-.4-.1-3-.35-0 th 3 $s; done; done
u	for r in 100 1e4; do for s in "2 .25" "1.6 .18"; do python -W ignore refr.py round-$r-.3-.03-3-.35-0 th 3 $s; done; done
r	for r in 100 1e4 1e6; do for s in "2 .3" "1.6 .24"; do python -W ignore refr.py ring-$r-1-.3-0-.35-0 th 3 $s; done; done
d	for r in 1 100; do for a in 1000 1e4; do for l in .008,.016,.03 .005,.01,.02,.04; do LAY=$l python -W ignore refr.py round-$r-1-1-0-0-$a th 3 2 .4; mv out/round-$r-1-1-0-0-${a}_th3_2_0.4.npz out/round-$r-1-1-0-0-${a}_L$l.npz; done; done; done
e	LAY=.01,.02,.04 python -W ignore refr.py round-100-.4-.1-3-.35-1000 th 3 2 .25; LAY=.008,.016,.032 python -W ignore refr.py round-100-.4-.1-3-.35-1000 th 3 1.7 .2
