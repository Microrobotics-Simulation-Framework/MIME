r9sca-0-c	python -W ignore jm.py C gb c_gb.json T=.1 && python -W ignore jm.py C gd c_gd.json T=.1
r9sca-0-b	python -W ignore jm.py B gb b_gb.json T=.1 && python -W ignore jm.py B gd b_gd.json T=.1
r9sca-0-s	python -W ignore jm.py S gb s_gb.json T=.1 && python -W ignore jm.py S gd s_gd.json T=.1 && python -W ignore jm.py So gb so_gb.json T=.05
r9sca-0-r	python -W ignore jref.py rm gb rm_gb.npz dt=.0125 && python -W ignore jref.py al gb al_gb.npz dt=.025 && python -W ignore jref.py al sb al_sb.npz dt=.025
r9sca-0-w	python -W ignore jsw.py old wb && python -W ignore jsw.py old wd && python -W ignore jsw.py ref wb r_wb.json q=0,.25,.5,.75,.9375 && python -W ignore jsw.py ref wd r_wd.json q=0,.25,.5,.75,.9375
r9sca-0-a	python -W ignore jsw.py form A wb a_wb.json part=0/16 dense=0 && python -W ignore jsw.py form C wb c_wb.json part=0/16 dense=0 && python -W ignore jsw.py form S wb s_wb.json part=0/16 dense=0
