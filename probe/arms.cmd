m1	for g in 0.1 0.03 0.01; do python -W ignore frun.py two-100-10-$g-0 n=7 top=7 tag=two-$g-hb2; done
m2	for g in 0.1 0.03 0.01; do python -W ignore frun.py two-100-10-$g-0 n=7 top=7 hb=1/3 tag=two-$g-hb3; done
m3	python -W ignore frun.py two-100-10-0.1-0 n=7 top=7 hb=1/4 tag=two-0.1-hb4; python -W ignore frun.py two-100-10-0.03-0 n=7 top=7 hb=1/4 tag=two-0.03-hb4
m4	python -W ignore frun.py two-100-10-0.01-0 n=7 top=7 hb=1/4 tag=two-0.01-hb4
m5	python -W ignore frun.py floorblock-545696 n=6 top=6 hb=1/3 tag=floorblock-545696-hb3
m6	python -W ignore frun.py pairone-545696 n=6 top=6 hb=1/3 tag=pairone-545696-hb3
