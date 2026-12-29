push1100	python vm.py out/push_1_100_.05.json scene=push_1_100 dt=.05
push10100	python vm.py out/push_10_100_.05.json scene=push_10_100 dt=.05
push100100	python vm.py out/push_100_100_.05.json scene=push_100_100 dt=.05
push1e4100	python vm.py out/push_1e4_100_.05.json scene=push_1e4_100 dt=.05
push110	python vm.py out/push_1_10_.05.json scene=push_1_10 dt=.05
push1010	python vm.py out/push_10_10_.05.json scene=push_10_10 dt=.05
push10010	python vm.py out/push_100_10_.05.json scene=push_100_10 dt=.05
push1e410	python vm.py out/push_1e4_10_.05.json scene=push_1e4_10 dt=.05
push11	python vm.py out/push_1_1_.05.json scene=push_1_1 dt=.05
push101	python vm.py out/push_10_1_.05.json scene=push_10_1 dt=.05
push1001	python vm.py out/push_100_1_.05.json scene=push_100_1 dt=.05
push1e41	python vm.py out/push_1e4_1_.05.json scene=push_1e4_1 dt=.05
cham1100100	python vm.py out/cham_1_100_100_.05.json scene=cham_1_100_100 dt=.05
cham110100	python vm.py out/cham_1_10_100_.05.json scene=cham_1_10_100 dt=.05
cham11100	python vm.py out/cham_1_1_100_.05.json scene=cham_1_1_100 dt=.05
lim100	python vm.py out/push_1e6_100_.05.json scene=push_1e6_100 dt=.05  && python vm.py out/push_1e6_100_.05_con.json scene=push_1e6_100 dt=.05 vol=0
lim10	python vm.py out/push_1e6_10_.05.json scene=push_1e6_10 dt=.05  && python vm.py out/push_1e6_10_.05_con.json scene=push_1e6_10 dt=.05 vol=0
lim1	python vm.py out/push_1e6_1_.05.json scene=push_1e6_1 dt=.05  && python vm.py out/push_1e6_1_.05_con.json scene=push_1e6_1 dt=.05 vol=0
