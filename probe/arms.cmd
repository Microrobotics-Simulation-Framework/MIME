s1	python -W ignore look.py V level 1 1e4 12 more ; python -W ignore acc.py V 1 0 p1,level:.1 ; python -W ignore t4x.py level:.5 1 .37 .21 0
s2	python -W ignore marchv.py V fall 1 3 ; python -W ignore marchv.py P fall 1 3 ; python -W ignore marchv.py Z fall 1 3 ; python -W ignore marchv.py V free 1 3 ; python -W ignore marchv.py P free 1 3 ; python -W ignore marchv.py Z free 1 3
s3	python -W ignore vol.py V 1
s4	python -W ignore again.py V side 1 1e4 12 ; python -W ignore t6.py V
