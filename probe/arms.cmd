r11lie-2-a	mkdir -p out ; python lie.py out/k6_H_p1.json S1 HARD passes=1
r11lie-2-b	mkdir -p out ; python lie.py out/k6_H_p3.json S1 HARD passes=3
r11lie-2-c	mkdir -p out ; python lie.py out/k6_H_p5.json S1 HARD passes=5
r11lie-2-d	mkdir -p out ; python lie.py out/k6_H_dt.json S1 HARD dt=.025 K=12
r11lie-2-e	mkdir -p out ; python lie.py out/k6_H_shift.json S1 HARD "lies=0:0;11:.0003;11:.001;11:.003;11:-.001"
r11lie-2-f	mkdir -p out ; python lie.py out/k6_H_room.json S1 HARD H=.125 sw=.0625
r11lie-2-g	mkdir -p out ; python lie.py out/k6_H_far.json S1 HARD gap=.5
r11lie-2-h	mkdir -p out ; python lie.py out/k6_H_eps.json S1 HARD eps=.25e-6
r11lie-2-i	mkdir -p out ; python lie.py out/k6_H_sums.json S1 HARD theta=.5 degree=14
r11lie-2-j	mkdir -p out ; python lie.py out/k6_H_K12.json S1 HARD K=12
r11lie-2-k	mkdir -p out ; python lie.py out/k6_slow.json S1 SLOW
r11lie-2-l	mkdir -p out ; python lie.py out/k6_F_D128.json S1 FLAGSHIP D.n=128
