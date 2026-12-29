b1	NT=4 python -W ignore truth.py ball1 2 .4; NT=4 python -W ignore truth.py ball1 1.5 .28; export INDOM=body; for l in .008,.016,.03 .005,.01,.02,.04; do LAY=$l LAYIN=$l NT=4 python -W ignore truth.py ball2 2 .45; done
b2	for s in caps1 caps2; do NT=4 python -W ignore truth.py $s 2 .25; NT=4 python -W ignore truth.py $s 1.6 .18; done
b3	for s in tail1 tail2; do NT=4 python -W ignore truth.py $s 2 .25; NT=4 python -W ignore truth.py $s 1.6 .18; done
b4	LAY=.01,.02,.04 NT=4 python -W ignore truth.py tail3 2 .22; LAY=.008,.016,.032 NT=4 python -W ignore truth.py tail3 1.7 .18
b5	for s in blob1 blob2; do NT=4 python -W ignore truth.py $s 2 .45; NT=4 python -W ignore truth.py $s 1.5 .3; done
