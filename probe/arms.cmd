fr0	python motion.py freeze a=.3 seed=0 && python motion.py freeze a=.1 seed=01
fr1	python motion.py freeze a=.3 seed=1 && python motion.py freeze a=.1 seed=11
fr2	python motion.py freeze a=.3 seed=2 && python motion.py freeze a=.1 seed=21
ra1	python motion.py ramp Re=1 n=20,40,80,160,320,640
ra10	python motion.py ramp Re=10 n=20,40,80,160,320,640
ra100	python motion.py ramp Re=100 n=20,40,80,160,320,640
ra1000	python motion.py ramp Re=1000 n=20,40,80,160,320,640
re3c	python motion.py rest a=.3 nest=c seed=3
re3m	python motion.py rest a=.3 nest=m seed=3
re1c	python motion.py rest a=.1 nest=c seed=3
re1m	python motion.py rest a=.1 nest=m seed=3
re01c	python motion.py rest a=.01 nest=c seed=3
re01m	python motion.py rest a=.01 nest=m seed=3
mv1W	python motion.py move Re=1 n=20 form=W && python motion.py move Re=1 n=40 form=W && python motion.py move Re=1 n=80 form=W && python motion.py move Re=1 n=160 form=W && python motion.py move Re=1 n=320 form=W && python motion.py move Re=1 n=640 form=W
mv1N	python motion.py move Re=1 n=20 form=N && python motion.py move Re=1 n=40 form=N && python motion.py move Re=1 n=80 form=N && python motion.py move Re=1 n=160 form=N && python motion.py move Re=1 n=320 form=N && python motion.py move Re=1 n=640 form=N
mv1R	python motion.py move Re=1 n=20 form=R && python motion.py move Re=1 n=40 form=R && python motion.py move Re=1 n=80 form=R && python motion.py move Re=1 n=160 form=R && python motion.py move Re=1 n=320 form=R && python motion.py move Re=1 n=640 form=R
mv1H	python motion.py move Re=1 n=20 form=H && python motion.py move Re=1 n=40 form=H && python motion.py move Re=1 n=80 form=H && python motion.py move Re=1 n=160 form=H && python motion.py move Re=1 n=320 form=H && python motion.py move Re=1 n=640 form=H
mv1F	python motion.py move Re=1 n=20 form=F && python motion.py move Re=1 n=40 form=F && python motion.py move Re=1 n=80 form=F && python motion.py move Re=1 n=160 form=F && python motion.py move Re=1 n=320 form=F && python motion.py move Re=1 n=640 form=F
mv100W	python motion.py move Re=100 n=20 form=W && python motion.py move Re=100 n=40 form=W && python motion.py move Re=100 n=80 form=W && python motion.py move Re=100 n=160 form=W && python motion.py move Re=100 n=320 form=W && python motion.py move Re=100 n=640 form=W
mv100N	python motion.py move Re=100 n=20 form=N && python motion.py move Re=100 n=40 form=N && python motion.py move Re=100 n=80 form=N && python motion.py move Re=100 n=160 form=N && python motion.py move Re=100 n=320 form=N && python motion.py move Re=100 n=640 form=N
mv100R	python motion.py move Re=100 n=20 form=R && python motion.py move Re=100 n=40 form=R && python motion.py move Re=100 n=80 form=R && python motion.py move Re=100 n=160 form=R && python motion.py move Re=100 n=320 form=R && python motion.py move Re=100 n=640 form=R
mv100H	python motion.py move Re=100 n=20 form=H && python motion.py move Re=100 n=40 form=H && python motion.py move Re=100 n=80 form=H && python motion.py move Re=100 n=160 form=H && python motion.py move Re=100 n=320 form=H && python motion.py move Re=100 n=640 form=H
mv100F	python motion.py move Re=100 n=20 form=F && python motion.py move Re=100 n=40 form=F && python motion.py move Re=100 n=80 form=F && python motion.py move Re=100 n=160 form=F && python motion.py move Re=100 n=320 form=F && python motion.py move Re=100 n=640 form=F
mv1000W	python motion.py move Re=1000 n=20 form=W && python motion.py move Re=1000 n=40 form=W && python motion.py move Re=1000 n=80 form=W && python motion.py move Re=1000 n=160 form=W && python motion.py move Re=1000 n=320 form=W && python motion.py move Re=1000 n=640 form=W
mv1000N	python motion.py move Re=1000 n=20 form=N && python motion.py move Re=1000 n=40 form=N && python motion.py move Re=1000 n=80 form=N && python motion.py move Re=1000 n=160 form=N && python motion.py move Re=1000 n=320 form=N && python motion.py move Re=1000 n=640 form=N
mv1000R	python motion.py move Re=1000 n=20 form=R && python motion.py move Re=1000 n=40 form=R && python motion.py move Re=1000 n=80 form=R && python motion.py move Re=1000 n=160 form=R && python motion.py move Re=1000 n=320 form=R && python motion.py move Re=1000 n=640 form=R
mv1000H	python motion.py move Re=1000 n=20 form=H && python motion.py move Re=1000 n=40 form=H && python motion.py move Re=1000 n=80 form=H && python motion.py move Re=1000 n=160 form=H && python motion.py move Re=1000 n=320 form=H && python motion.py move Re=1000 n=640 form=H
mv1000F	python motion.py move Re=1000 n=20 form=F && python motion.py move Re=1000 n=40 form=F && python motion.py move Re=1000 n=80 form=F && python motion.py move Re=1000 n=160 form=F && python motion.py move Re=1000 n=320 form=F && python motion.py move Re=1000 n=640 form=F
