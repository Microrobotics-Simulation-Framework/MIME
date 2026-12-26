r5atr_d3	python f2.py out.json disc .3 .6,.3,.2,.15,.1 A,A1,S,H,S0
r5atr_l3	python f2.py out.json level .3 .6,.3,.2,.15,.1 A,A1,S,H,S0
r5atr_t3	python f2.py out.json tilt .3 .6,.3,.2,.15,.1 A,A1,S,H,S0
r5atr_d1	python f2.py out.json disc .1 .2,.1,.0666666666666666667,.05 A,A1,S,H
r5atr_l1	python f2.py out.json level .1 .2,.1,.0666666666666666667,.05 A,A1,S,H
r5atr_t1	python f2.py out.json tilt .1 .2,.1,.0666666666666666667,.05 A,A1,S,H
r5atr_d3a	python f2.py out.json disc .3 .6,.3,.2,.15,.1 A,A1,S fit=1
r5atr_l3a	python f2.py out.json level .3 .6,.3,.2,.15,.1 A,A1,S fit=1
r5atr_d3b	python f2.py out.json disc .3 .6,.3,.2,.15,.1 A,A1,S fit=2
r5atr_l3b	python f2.py out.json level .3 .6,.3,.2,.15,.1 A,A1,S fit=2
r5atr_f1	sh -c "for g in .1 .03 .01 .001; do for s in disc level tilt; do python f2.py o_$s$g.json $s $g .5 A,S,H,S0; done; done"
r5atr_f2	sh -c "for g in .1 .03 .01 .001; do for s in disc level tilt; do python f2.py o_$s$g.json $s $g .5 S,H n=12 sub=3; done; done"
r5atr_f3	sh -c "for g in .3 .1 .03 .01 .001; do for s in disc level tilt; do python f2.py o_$s$g.json $s $g 1.,.25 S,H; done; done"
r5atr_g3	sh -c "for s in disc level; do for G in .5 .75 1.5 2; do python f2.py o_$s$G.json $s .3 .3,.2,.15 S,H G=$G; done; done"
