r10tss-d22-relstiff	python drv.py relstiff_a.json scene=relstiff dt=0.00625 f=1 && python drv.py relstiff_c.json scene=relstiff dt=0.00625 f=1.4 && python drv.py relstiff_h.json scene=relstiff dt=0.003125 f=1.4
r10tss-d22-stiff0	python drv.py relstiff_law0.json scene=relstiff dt=0.00625 f=1 law=0 || true
