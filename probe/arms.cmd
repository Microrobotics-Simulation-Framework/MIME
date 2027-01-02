r11jb-oa-rsg-h-ta	mkdir -p out ; timeout 3400 python drv.py out/T_rSG_HARD_a.json scene=file file=jbs.json name=rSG_HARD dt=.00625 f=1 twin=16 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
r11jb-oa-rsg-h-tb	mkdir -p out ; timeout 3400 python drv.py out/T_rSG_HARD_b.json scene=file file=jbs.json name=rSG_HARD dt=.003125 f=1 twin=32 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
r11jb-oa-rsg-h-tm	mkdir -p out ; timeout 3400 python drv.py out/T_rSG_HARD_m.json scene=file file=jbs.json name=rSG_HARD dt=.00625 f=0.7 twin=16 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
r11jb-oa-rsp-h-ta	mkdir -p out ; timeout 3400 python drv.py out/T_rSP_HARD_a.json scene=file file=jbs.json name=rSP_HARD dt=.00625 f=1 twin=16 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
r11jb-oa-rsp-h-tb	mkdir -p out ; timeout 3400 python drv.py out/T_rSP_HARD_b.json scene=file file=jbs.json name=rSP_HARD dt=.003125 f=1 twin=32 g_lay=.02 g_laywall=.04 g_hc=.003 g_hmax=.35
