z0_off	python -B mv.py out/z0_off.json case=press dt=.001 g=.015 V=.5 n=4 rule=off w=0 off=0
z0_code	python -B mv.py out/z0_code.json case=press dt=.001 g=.015 V=.5 n=4 rule=code w=0 off=0
z0_dry	python -B mv.py out/z0_dry.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=0 off=0 dry=1
z0_dryoff	python -B mv.py out/z0_dryoff.json case=press dt=.001 g=.015 V=.5 n=4 rule=off w=0 off=0 dry=1
zc_dry	python -B mv.py out/zc_dry.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=-1 off=-.002 dry=1
zg_dry	python -B mv.py out/zg_dry.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=0 off=.37 dry=1
zg	python -B mv.py out/zg.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=0 off=.37
za_B	python -B mv.py out/za_B.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=-1 off=-.001999999 arm=B0 zero=1
zb_B	python -B mv.py out/zb_B.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=-1 off=-.002000001 arm=B0 zero=1
ze_B	python -B mv.py out/ze_B.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=-1 off=-.001999999999 arm=B0 zero=1
ze_D	python -B mv.py out/ze_D.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=-1 off=-.001999999999 direct=1
z0_B	python -B mv.py out/z0_B.json case=press dt=.001 g=.015 V=.5 n=4 rule=on w=0 off=0 dry=1 arm=B0 zero=1
