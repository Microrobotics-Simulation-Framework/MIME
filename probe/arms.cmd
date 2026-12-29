push1100	python vm.py out/push_1_100_.025.json scene=push_1_100 dt=.025
push110	python vm.py out/push_1_10_.025.json scene=push_1_10 dt=.025
push11	python vm.py out/push_1_1_.025.json scene=push_1_1 dt=.025
push10100	python vm.py out/push_10_100_.025.json scene=push_10_100 dt=.025
push1e4100	python vm.py out/push_1e4_100_.025.json scene=push_1e4_100 dt=.025
cham1100100	python vm.py out/cham_1_100_100_.025.json scene=cham_1_100_100 dt=.025
cham110100	python vm.py out/cham_1_10_100_.025.json scene=cham_1_10_100 dt=.025
cham11100	python vm.py out/cham_1_1_100_.025.json scene=cham_1_1_100 dt=.025
ctl	python vm.py out/push_1_100_.05_nov.json scene=push_1_100 dt=.05 v=0 && python vm.py out/cham_1_100_100_.05_nov.json scene=cham_1_100_100 dt=.05 v=0
hp	python vm.py out/push_1_100_.05_half.json scene=push_1_100 dt=.05 h=.5
hc	python vm.py out/cham_1_100_100_.05_half.json scene=cham_1_100_100 dt=.05 h=.5
con	python ref.py out/ref_push_1e6_100.npz push_1e6_100 1.5 .00625 && python ref0.py out/ref0_push_1e6_100.npz push_1e6_100 1.5 .00625
