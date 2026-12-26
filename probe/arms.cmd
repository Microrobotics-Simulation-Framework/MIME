rc0	python fem.py rc0.json bR=0.1983 sig=0.1078 g0d=0.6653 p0r=8.558 nu=0.3378 G=1.143 mu=1.603 tend=4.0 && python ref.py ec0.json bR=0.1983 sig=0.1078 g0d=0.6653 p0r=8.558 nu=0.3378 G=1.143 mu=1.603 tend=4.0
rc1	python fem.py rc1.json bR=0.1406 sig=0.08181 g0d=0.7814 p0r=7.468 nu=0.2497 G=1.076 mu=1.405 tend=4.0 && python ref.py ec1.json bR=0.1406 sig=0.08181 g0d=0.7814 p0r=7.468 nu=0.2497 G=1.076 mu=1.405 tend=4.0
rc2	python fem.py rc2.json bR=0.1039 sig=0.08122 g0d=0.884 p0r=3.478 nu=0.3094 G=3.33 mu=1.46 tend=4.0 && python ref.py ec2.json bR=0.1039 sig=0.08122 g0d=0.884 p0r=3.478 nu=0.3094 G=3.33 mu=1.46 tend=4.0
rc3	python fem.py rc3.json bR=0.06654 sig=0.08954 g0d=1.197 p0r=10.22 nu=0.3789 G=1.322 mu=1.301 tend=4.0 && python ref.py ec3.json bR=0.06654 sig=0.08954 g0d=1.197 p0r=10.22 nu=0.3789 G=1.322 mu=1.301 tend=4.0
rc4	python fem.py rc4.json bR=0.05182 sig=0.1088 g0d=1.14 p0r=4.442 nu=0.2162 G=1.622 mu=0.773 tend=4.0 && python ref.py ec4.json bR=0.05182 sig=0.1088 g0d=1.14 p0r=4.442 nu=0.2162 G=1.622 mu=0.773 tend=4.0
rc5	python fem.py rc5.json bR=0.04074 sig=0.09629 g0d=0.9186 p0r=5.807 nu=0.2927 G=1.719 mu=1.431 tend=4.0 && python ref.py ec5.json bR=0.04074 sig=0.09629 g0d=0.9186 p0r=5.807 nu=0.2927 G=1.719 mu=1.431 tend=4.0
rc6	python fem.py rc6.json bR=0.02889 sig=0.09188 g0d=0.9314 p0r=3.142 nu=0.3728 G=2.83 mu=0.686 tend=4.0 && python ref.py ec6.json bR=0.02889 sig=0.09188 g0d=0.9314 p0r=3.142 nu=0.3728 G=2.83 mu=0.686 tend=4.0
rc7	python fem.py rc7.json bR=0.0194 sig=0.1159 g0d=0.888 p0r=17.1 nu=0.3117 G=2.573 mu=0.6047 tend=4.0 && python ref.py ec7.json bR=0.0194 sig=0.1159 g0d=0.888 p0r=17.1 nu=0.3117 G=2.573 mu=0.6047 tend=4.0
rc8	python fem.py rc8.json bR=0.01443 sig=0.1021 g0d=0.7263 p0r=16.03 nu=0.3633 G=2.54 mu=1.534 tend=4.0 && python ref.py ec8.json bR=0.01443 sig=0.1021 g0d=0.7263 p0r=16.03 nu=0.3633 G=2.54 mu=1.534 tend=4.0
rc9	python fem.py rc9.json bR=0.01037 sig=0.1472 g0d=0.6068 p0r=16.1 nu=0.3221 G=3.176 mu=0.5077 tend=4.0 && python ref.py ec9.json bR=0.01037 sig=0.1472 g0d=0.6068 p0r=16.1 nu=0.3221 G=3.176 mu=0.5077 tend=4.0
ro0	python fem.py ro0.json bR=0.1545 sig=0.1054 g0d=1.131 p0r=9.123 nu=0.2206 G=2.47 mu=1.152 release=2.705 pull=0.222 gopen=11.0 && python ref.py eo0.json bR=0.1545 sig=0.1054 g0d=1.131 p0r=9.123 nu=0.2206 G=2.47 mu=1.152 release=2.705 pull=0.222 gopen=11.0
ro1	python fem.py ro1.json bR=0.0698 sig=0.1191 g0d=0.7955 p0r=17.0 nu=0.2872 G=1.169 mu=0.7617 release=2.755 pull=0.3327 gopen=11.0 && python ref.py eo1.json bR=0.0698 sig=0.1191 g0d=0.7955 p0r=17.0 nu=0.2872 G=1.169 mu=0.7617 release=2.755 pull=0.3327 gopen=11.0
ro2	python fem.py ro2.json bR=0.02932 sig=0.08701 g0d=0.6385 p0r=4.492 nu=0.2868 G=3.504 mu=0.8712 release=2.274 pull=0.1529 gopen=11.0 && python ref.py eo2.json bR=0.02932 sig=0.08701 g0d=0.6385 p0r=4.492 nu=0.2868 G=3.504 mu=0.8712 release=2.274 pull=0.1529 gopen=11.0
ro3	python fem.py ro3.json bR=0.01522 sig=0.1386 g0d=0.9007 p0r=5.23 nu=0.2341 G=3.934 mu=1.498 release=2.482 pull=0.3566 gopen=11.0 && python ref.py eo3.json bR=0.01522 sig=0.1386 g0d=0.9007 p0r=5.23 nu=0.2341 G=3.934 mu=1.498 release=2.482 pull=0.3566 gopen=11.0
rs0	python fem.py rs0.json bR=0.1556 sig=0.1514 g0d=0.8364 p0r=10.53 nu=0.237 G=2.425 mu=0.7312 tend=1.0 && python ref.py es0.json bR=0.1556 sig=0.1514 g0d=0.8364 p0r=10.53 nu=0.237 G=2.425 mu=0.7312 side=0.01 tend=7.0
rs1	python fem.py rs1.json bR=0.06044 sig=0.1506 g0d=0.6202 p0r=7.642 nu=0.3558 G=1.027 mu=0.8318 tend=1.0 && python ref.py es1.json bR=0.06044 sig=0.1506 g0d=0.6202 p0r=7.642 nu=0.3558 G=1.027 mu=0.8318 side=0.01 tend=7.0
rs2	python fem.py rs2.json bR=0.02622 sig=0.1023 g0d=1.153 p0r=23.08 nu=0.3222 G=1.671 mu=0.8214 tend=1.0 && python ref.py es2.json bR=0.02622 sig=0.1023 g0d=1.153 p0r=23.08 nu=0.3222 G=1.671 mu=0.8214 side=0.01 tend=7.0
rt0	python ref.py et0.json bR=0.1662 sig=0.1476 g0d=0.9549 p0r=15.41 nu=0.2742 G=2.354 mu=0.8203 R2=10.58 G2=4.051 tend=4.0
rt1	python ref.py et1.json bR=0.09931 sig=0.07219 g0d=0.7149 p0r=8.424 nu=0.3669 G=1.022 mu=0.9226 R2=9.595 G2=2.137 tend=4.0
rt2	python ref.py et2.json bR=0.05345 sig=0.1099 g0d=1.136 p0r=22.14 nu=0.3465 G=3.83 mu=0.7298 R2=9.052 G2=2.704 tend=4.0
rt3	python ref.py et3.json bR=0.02982 sig=0.1479 g0d=0.7091 p0r=3.282 nu=0.3172 G=1.173 mu=1.818 R2=10.76 G2=1.117 tend=4.0
rt4	python ref.py et4.json bR=0.01471 sig=0.1329 g0d=0.9044 p0r=5.267 nu=0.2919 G=1.515 mu=1.109 R2=10.25 G2=4.236 tend=4.0
rto0	python ref.py eto0.json bR=0.1183 sig=0.08879 g0d=0.711 p0r=5.056 nu=0.2995 G=1.236 mu=0.7717 R2=6.442 G2=4.229 release=1.59 pull=0.1727 gopen=11.0
