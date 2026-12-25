k00	mkdir -p out && python arm.py out x:n8 x:n17 x:n19
k01	mkdir -p out && python arm.py out x:n21 x:p7_0.03 x:xa_z
k02	mkdir -p out && python arm.py out x:xe_m9 x:xe_m6 x:xa_p3
k03	mkdir -p out && python arm.py out x:p12_0.03 x:p14_0.01 x:xe_m3
k04	mkdir -p out && python arm.py out x:xe_z x:xe_p9 x:xe_p6
k05	mkdir -p out && python arm.py out x:xe_p3 m:b:0:3 m:b:12:3
k06	mkdir -p out && python arm.py out m:d1:5:3 m:d2:5:4 m:d1:5:5
k07	mkdir -p out && python arm.py out m:c:1:4 s:d3s1:3 s:d5s1:3
k08	mkdir -p out && python arm.py out s:d5s3:3 s:d3s1:5 m:b:20:3
k09	mkdir -p out && python arm.py out m:b:3:3
kc6	mkdir -p out && python arm.py out m:c:6:7
kf6	mkdir -p out && python arm.py out m:f2:6:6
f00	mkdir -p out && python arm.py out f:0 f:21 f:42
f01	mkdir -p out && python arm.py out f:1 f:22 f:43
f02	mkdir -p out && python arm.py out f:2 f:23 f:44
f03	mkdir -p out && python arm.py out f:3 f:24 f:45
f04	mkdir -p out && python arm.py out f:4 f:25 f:46
f05	mkdir -p out && python arm.py out f:5 f:26 f:47
f06	mkdir -p out && python arm.py out f:6 f:27 f:48
f07	mkdir -p out && python arm.py out f:7 f:28 f:49
f08	mkdir -p out && python arm.py out f:8 f:29 f:50
f09	mkdir -p out && python arm.py out f:9 f:30 f:51
f10	mkdir -p out && python arm.py out f:10 f:31 f:52
f11	mkdir -p out && python arm.py out f:11 f:32 f:53
f12	mkdir -p out && python arm.py out f:12 f:33 f:54
f13	mkdir -p out && python arm.py out f:13 f:34 f:55
f14	mkdir -p out && python arm.py out f:14 f:35 f:56
f15	mkdir -p out && python arm.py out f:15 f:36 f:57
f16	mkdir -p out && python arm.py out f:16 f:37 f:58
f17	mkdir -p out && python arm.py out f:17 f:38 f:59
f18	mkdir -p out && python arm.py out f:18 f:39 f:40
f19	mkdir -p out && python arm.py out f:19 f:20 f:41
b0	mkdir -p out && python arm.py out b:vo:0:1e-3 b:vo:0:1e-6 b:vo:0:1e-9 b:vo:0:-1e-6
b1	mkdir -p out && python arm.py out b:vo:1:1e-10 b:vi:0:1e-3 b:vi:0:1e-6 b:vi:0:1e-9
b2	mkdir -p out && python arm.py out b:vi:0:-1e-6 b:vi:1:1e-10 b:ed:0:1e-3 b:ed:0:1e-6
b3	mkdir -p out && python arm.py out b:ed:0:1e-9 b:ed:0:-1e-6 b:ed:1:1e-10 b:po:0:1e-3
b4	mkdir -p out && python arm.py out b:po:0:1e-6 b:po:0:1e-9 b:po:0:-1e-6 b:po:1:1e-10
s0	mkdir -p out && python arm.py out hole:0.3:u hole:0.1:u hole:0.05:u hole:0.03:u hole:0.01:u hole:0.005:u hole:0.003:u hole:5e-4:u hole:0.3:h hole:0.1:h
s1	mkdir -p out && python arm.py out hole:0.05:h hole:0.03:h hole:0.01:h hole:0.005:h hole:0.003:h hole:5e-4:h hole:0.3:t hole:0.1:t hole:0.05:t hole:0.03:t
s2	mkdir -p out && python arm.py out hole:0.01:t hole:0.005:t hole:0.003:t hole:5e-4:t slit:0.3:u slit:0.1:u slit:0.03:u slit:0.01:u slit:0.003:u slit:0.3:h
s3	mkdir -p out && python arm.py out slit:0.1:h slit:0.03:h slit:0.01:h slit:0.003:h plate:1e-1:u plate:1e-2:u plate:1e-3:u plate:1e-4:u plate:1e-6:u plate:1e-8:u
s4	mkdir -p out && python arm.py out plate:1e-10:u plate:1e-1:h plate:1e-2:h plate:1e-3:h plate:1e-4:h plate:1e-6:h plate:1e-8:h plate:1e-10:h corner:1e-1:h corner:1e-2:h
s5	mkdir -p out && python arm.py out corner:1e-3:h corner:1e-4:h corner:1e-6:h corner:1e-8:h corner:1e-10:h sealed:u sealed:h
w4	mkdir -p out && python arm.py out w:4:1
w0a	mkdir -p out && python arm.py out w:0:0.5:0
w0b	mkdir -p out && python arm.py out w:0:0.5:1
