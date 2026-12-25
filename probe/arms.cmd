a-hang	python run_alg.py hang 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-hangfine	python run_alg.py hangfine 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-corner3	python run_alg.py corner3 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-jump2	python run_alg.py jump2 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-twobit	python run_alg.py twobit 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-regions2	python run_alg.py regions2 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-regions3	python run_alg.py regions3 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-pocket	python run_alg.py pocket 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-sliver	python run_alg.py sliver 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-sliverhang	python run_alg.py sliverhang 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
a-plain	python run_alg.py plain 1e-1,1e-2,1e-3,1e-4,1e-6,1e-8,1e-10
n-4	python run_alg.py plain,hang,sliver 1e-3 4
n-8	python run_alg.py plain,hang,sliver 1e-3 8
n-10	python run_alg.py plain,hang,sliver 1e-3 10
t-tips	python run_throat.py tips 1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6
t-tips0	python run_throat.py tips0 1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6
t-tipsin	python run_throat.py tipsin 1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6
t-tipsv	python run_throat.py tipsv 1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6
t-slit	python run_throat.py slit 1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6
t-slitob	python run_throat.py slitob 1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6
s-sep	python specials.py sep
s-onesided	python specials.py onesided
s-merge	python specials.py merge
