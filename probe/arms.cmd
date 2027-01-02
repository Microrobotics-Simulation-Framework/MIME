r11jb-ec-rsg-f-tm	mkdir -p out ; timeout 3400 python drv.py out/T_rSG_FLAGSHIP_m.json scene=file file=jbs.json name=rSG_FLAGSHIP dt=.00625 f=0.7 twin=16 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
r11jb-ec-rsp-f-ta	mkdir -p out ; timeout 3400 python drv.py out/T_rSP_FLAGSHIP_a.json scene=file file=jbs.json name=rSP_FLAGSHIP dt=.00625 f=1 twin=16 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
r11jb-ec-rsp-f-tb	mkdir -p out ; timeout 3400 python drv.py out/T_rSP_FLAGSHIP_b.json scene=file file=jbs.json name=rSP_FLAGSHIP dt=.003125 f=1 twin=32 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
