s1m3alo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 1 out/s1m3alo_$n.json 1 2 none 0.001 $n fixed,snap,k0.5_lin,k1_lin; done
s1m3ami	mkdir -p out && for n in 320; do python -B motion_r.py 1 out/s1m3ami_$n.json 1 2 none 0.001 $n fixed,snap,k0.5_lin,k1_lin; done
s1m3ahi	mkdir -p out && for n in 640; do python -B motion_r.py 1 out/s1m3ahi_$n.json 1 2 none 0.001 $n fixed,snap,k0.5_lin,k1_lin; done
s1m3blo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 1 out/s1m3blo_$n.json 1 2 none 0.001 $n fixed,k2_lin,k3_lin,true_lin; done
s1m3bmi	mkdir -p out && for n in 320; do python -B motion_r.py 1 out/s1m3bmi_$n.json 1 2 none 0.001 $n fixed,k2_lin,k3_lin,true_lin; done
s1m3bhi	mkdir -p out && for n in 640; do python -B motion_r.py 1 out/s1m3bhi_$n.json 1 2 none 0.001 $n fixed,k2_lin,k3_lin,true_lin; done
s1m3clo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 1 out/s1m3clo_$n.json 1 2 none 0.001 $n fixed,k1_flat,true_flat,fade_flat; done
s1m3cmi	mkdir -p out && for n in 320; do python -B motion_r.py 1 out/s1m3cmi_$n.json 1 2 none 0.001 $n fixed,k1_flat,true_flat,fade_flat; done
s1m3chi	mkdir -p out && for n in 640; do python -B motion_r.py 1 out/s1m3chi_$n.json 1 2 none 0.001 $n fixed,k1_flat,true_flat,fade_flat; done
s1m2alo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 1 out/s1m2alo_$n.json 1 2 none 0.01 $n fixed,snap,k0.5_lin,k1_lin; done
s1m2ami	mkdir -p out && for n in 320; do python -B motion_r.py 1 out/s1m2ami_$n.json 1 2 none 0.01 $n fixed,snap,k0.5_lin,k1_lin; done
s1m2ahi	mkdir -p out && for n in 640; do python -B motion_r.py 1 out/s1m2ahi_$n.json 1 2 none 0.01 $n fixed,snap,k0.5_lin,k1_lin; done
s1m2blo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 1 out/s1m2blo_$n.json 1 2 none 0.01 $n fixed,k2_lin,k3_lin,true_lin; done
s1m2bmi	mkdir -p out && for n in 320; do python -B motion_r.py 1 out/s1m2bmi_$n.json 1 2 none 0.01 $n fixed,k2_lin,k3_lin,true_lin; done
s1m2bhi	mkdir -p out && for n in 640; do python -B motion_r.py 1 out/s1m2bhi_$n.json 1 2 none 0.01 $n fixed,k2_lin,k3_lin,true_lin; done
s1m2clo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 1 out/s1m2clo_$n.json 1 2 none 0.01 $n fixed,k1_flat,true_flat,fade_flat; done
s1m2cmi	mkdir -p out && for n in 320; do python -B motion_r.py 1 out/s1m2cmi_$n.json 1 2 none 0.01 $n fixed,k1_flat,true_flat,fade_flat; done
s1m2chi	mkdir -p out && for n in 640; do python -B motion_r.py 1 out/s1m2chi_$n.json 1 2 none 0.01 $n fixed,k1_flat,true_flat,fade_flat; done
s4m3alo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 4 out/s4m3alo_$n.json 1 2 none 0.001 $n fixed,snap,k0.5_lin,k1_lin; done
s4m3ami	mkdir -p out && for n in 320; do python -B motion_r.py 4 out/s4m3ami_$n.json 1 2 none 0.001 $n fixed,snap,k0.5_lin,k1_lin; done
s4m3blo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 4 out/s4m3blo_$n.json 1 2 none 0.001 $n fixed,k2_lin,k3_lin,true_lin; done
s4m3bmi	mkdir -p out && for n in 320; do python -B motion_r.py 4 out/s4m3bmi_$n.json 1 2 none 0.001 $n fixed,k2_lin,k3_lin,true_lin; done
s4m3clo	mkdir -p out && for n in 20 40 80 160; do python -B motion_r.py 4 out/s4m3clo_$n.json 1 2 none 0.001 $n fixed,k1_flat,true_flat,fade_flat; done
s4m3cmi	mkdir -p out && for n in 320; do python -B motion_r.py 4 out/s4m3cmi_$n.json 1 2 none 0.001 $n fixed,k1_flat,true_flat,fade_flat; done
s1m3xk1lin	mkdir -p out && for n in 1280; do python -B motion_r.py 1 out/s1m3xk1lin_$n.json 1 2 none 0.001 $n fixed,k1_lin; done
s1m3xk2lin	mkdir -p out && for n in 1280; do python -B motion_r.py 1 out/s1m3xk2lin_$n.json 1 2 none 0.001 $n fixed,k2_lin; done
s1m3xk3lin	mkdir -p out && for n in 1280; do python -B motion_r.py 1 out/s1m3xk3lin_$n.json 1 2 none 0.001 $n fixed,k3_lin; done
s1m3xtruelin	mkdir -p out && for n in 1280; do python -B motion_r.py 1 out/s1m3xtruelin_$n.json 1 2 none 0.001 $n fixed,true_lin; done
s1m3xk1flat	mkdir -p out && for n in 1280; do python -B motion_r.py 1 out/s1m3xk1flat_$n.json 1 2 none 0.001 $n fixed,k1_flat; done
