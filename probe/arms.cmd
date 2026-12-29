lim100	python vm.py out/push_1e6_100_.05.json scene=push_1e6_100 dt=.05  && python vm.py out/push_1e6_100_.05_con.json scene=push_1e6_100 dt=.05 vol=0
lim10	python vm.py out/push_1e6_10_.05.json scene=push_1e6_10 dt=.05  && python vm.py out/push_1e6_10_.05_con.json scene=push_1e6_10 dt=.05 vol=0
lim1	python vm.py out/push_1e6_1_.05.json scene=push_1e6_1 dt=.05  && python vm.py out/push_1e6_1_.05_con.json scene=push_1e6_1 dt=.05 vol=0
p1e-5	python vm.py out/cham_1_10_100_.05_p1e-5.json scene=cham_1_10_100 dt=.05 pay=1e-5
p1e-7	python vm.py out/cham_1_10_100_.05_p1e-7.json scene=cham_1_10_100 dt=.05 pay=1e-7
