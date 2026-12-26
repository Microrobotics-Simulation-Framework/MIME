r5brw-thk-05	python one.py t0.05 1,.5,.25 0,100,10000 m,s1.5,s1,s1.5/.5,s1.5/2 && python one.py t0.05 .125 0,100,10000 m,s1.5
r5brw-thk-05-f	python one.py t0.05 .0625 10000 m,s1.5
r5brw-thk-1	python one.py t0.1 1,.5,.25 0,100,10000 m,s1.5,s1,s1.5/.5,s1.5/2 && python one.py t0.1 .125 0,100,10000 m,s1.5
r5brw-thk-1-f	python one.py t0.1 .0625 10000 m,s1.5
r5brw-thk-2	python one.py t0.2 1,.5,.25 0,100,10000 m,s1.5,s1,s1.5/.5,s1.5/2 && python one.py t0.2 .125 0,100,10000 m,s1.5
r5brw-thk-2-f	python one.py t0.2 .0625 10000 m,s1.5
r5brw-thk-5	python one.py t0.5 1,.5,.25 0,100,10000 m,s1.5,s1,s1.5/.5,s1.5/2 && python one.py t0.5 .125 0,100,10000 m,s1.5
r5brw-thk-5-f	python one.py t0.5 .0625 10000 m,s1.5
r5brw-pl-m	python march.py plate ramp 1 m 16 && python march.py plate ramp .5 m 16 && python march.py plate ramp .25 m 16 && python march.py plate const 1 m 16 && python march.py plate const .5 m 16 && python march.py plate const .25 m 16
r5brw-dc-c-m	python march.py disc const .5 m && python march.py disc const 1 m && python march.py disc const .25 m
r5brw-dc-f-m	python march.py disc const .125 m
r5brw-pl-s15	python march.py plate ramp 1 s1.5 16 && python march.py plate ramp .5 s1.5 16 && python march.py plate ramp .25 s1.5 16 && python march.py plate const 1 s1.5 16 && python march.py plate const .5 s1.5 16 && python march.py plate const .25 s1.5 16
r5brw-dc-c-s15	python march.py disc const .5 s1.5 && python march.py disc const 1 s1.5 && python march.py disc const .25 s1.5
r5brw-dc-f-s15	python march.py disc const .125 s1.5
r5brw-ph	python one.py a,on,ta,da 1,.5,.25 0,10000 s1.5 phase=.25 && python one.py a,on,ta,da 1,.5,.25 0,10000 s1.5 phase=.5 && python one.py a,on,ta,da 1,.5,.25 0,10000 s1.5 phase=.75
