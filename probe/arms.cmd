r11jb-ad-rsg-f-ta	mkdir -p out ; timeout 3400 python drv.py out/T_rSG_FLAGSHIP_a.json scene=file file=jbs.json name=rSG_FLAGSHIP dt=.00625 f=1 twin=16 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
r11jb-ad-rsg-f-tb	mkdir -p out ; timeout 3400 python drv.py out/T_rSG_FLAGSHIP_b.json scene=file file=jbs.json name=rSG_FLAGSHIP dt=.003125 f=1 twin=32 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
