L_100_mid	python lid.py out/L_100_mid.json n=32 dt=.05 T=8 G=100 var=mid rest=1
L_100_end	python lid.py out/L_100_end.json n=32 dt=.05 T=8 G=100 var=end rest=1
L_1e4_mid	python lid.py out/L_1e4_mid.json n=32 dt=.05 T=8 G=1e4 var=mid rest=1
L_1e4_end	python lid.py out/L_1e4_end.json n=32 dt=.05 T=8 G=1e4 var=end rest=1
L_1e6_mid	python lid.py out/L_1e6_mid.json n=32 dt=.05 T=8 G=1e6 var=mid rest=1
L_1e6_end	python lid.py out/L_1e6_end.json n=32 dt=.05 T=8 G=1e6 var=end rest=1
S_1_mid_.05	python lid.py out/S_1_mid_.05.json n=32 dt=.05 T=2.5 G=1 var=mid rest=1 st=1.5 lid=0 x0=.5 mu=.001 passes=5
S_1_mid_.0125	python lid.py out/S_1_mid_.0125.json n=32 dt=.0125 T=2.5 G=1 var=mid rest=1 st=1.5 lid=0 x0=.5 mu=.001 passes=5
S_1_end_.05	python lid.py out/S_1_end_.05.json n=32 dt=.05 T=2.5 G=1 var=end rest=1 st=1.5 lid=0 x0=.5 mu=.001 passes=5
S_1_end_.0125	python lid.py out/S_1_end_.0125.json n=32 dt=.0125 T=2.5 G=1 var=end rest=1 st=1.5 lid=0 x0=.5 mu=.001 passes=5
S_100_mid_.05	python lid.py out/S_100_mid_.05.json n=32 dt=.05 T=2.5 G=100 var=mid rest=1 st=1.5 lid=0 x0=.5 mu=.001 passes=5
S_100_mid_.0125	python lid.py out/S_100_mid_.0125.json n=32 dt=.0125 T=2.5 G=100 var=mid rest=1 st=1.5 lid=0 x0=.5 mu=.001 passes=5
S_100_end_.05	python lid.py out/S_100_end_.05.json n=32 dt=.05 T=2.5 G=100 var=end rest=1 st=1.5 lid=0 x0=.5 mu=.001 passes=5
S_100_end_.0125	python lid.py out/S_100_end_.0125.json n=32 dt=.0125 T=2.5 G=100 var=end rest=1 st=1.5 lid=0 x0=.5 mu=.001 passes=5
