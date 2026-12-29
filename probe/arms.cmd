k1	for a in "core=(.5,1e4) hb=.25 tag=core-hb25" "core=(.5,1e4,0) tag=plain" "core=(.5,1e4,0) hb=.25 tag=plain-hb25" "core=(.5,1e6) hb=.25 tag=core6-hb25"; do python -W ignore runr.py round-100-1-1-0-0-0 $a n=7 top=8; done
k2	python -W ignore runr.py round-100-1-1-0-0-0 "core=(.5,1e4)" h=.5 n=6 top=7 tag=core-h5
