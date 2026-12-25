s10	python press.py s10.json sig=.1 Hs=3 dt0=.03 grow_t=1.2 tend=5
s10h	python press.py s10h.json sig=.1 Hs=3 dt0=.015 grow_t=1.1 tend=5
s10m	python press.py s10m.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5
s10f	python press.py s10f.json sig=.1 Hs=3 dt0=.03 grow_t=1.2 tend=5 fgam=4
s10p	python press.py s10p.json sig=.1 Hs=3 dt0=.03 grow_t=1.2 tend=5 rot=.35 ox=.7
s10q	python press.py s10q.json sig=.1 Hs=3 dt0=.03 grow_t=1.2 tend=5 Q=0
s06	python press.py s06.json sig=.06 Hs=3 dt0=.01 grow_t=1.2 tend=5
s06h	python press.py s06h.json sig=.06 Hs=3 dt0=.005 grow_t=1.1 tend=5
s036	python press.py s036.json sig=.036 Hs=3 dt0=.004 grow_t=1.2 tend=4
s022	python press.py s022.json sig=.022 Hs=3 dt0=.0015 grow_t=1.2 tend=4
off	python press.py off.json sig=.1 Hs=3 dt0=.03 grow_t=1.2 tend=5 law=off
offc	python press.py offc.json sig=.1 Hs=3 dt0=.03 grow_t=1.2 tend=30 law=off K_film=2
offh	python press.py offh.json sig=.1 Hs=3 dt0=.015 grow_t=1.1 tend=5 law=off
rel	python press.py rel.json sig=.1 Hs=3 dt0=.03 grow_t=1.2 tend=12 release=4
hit0	python press.py hit0.json sig=.1 Hs=3 dt0=.11 grow_t=1. mu=.0003 v0=.03 push=0 transport=0 tend=8
hit1	python press.py hit1.json sig=.1 Hs=3 dt0=.11 grow_t=1. mu=.0003 v0=.03 push=0 transport=1 tend=8
l10	python lub.py l10.json bR=.2 sig=.1 Hb=.03 dt0=.03 grow_t=1.2 tend=5
l10h	python lub.py l10h.json bR=.2 sig=.1 Hb=.03 dt0=.015 grow_t=1.1 tend=5
l10f	python lub.py l10f.json bR=.2 sig=.1 Hb=.015 dt0=.003 grow_t=1.03 tend=5
l06	python lub.py l06.json bR=.2 sig=.06 Hb=.03 dt0=.01 grow_t=1.2 tend=5
l06f	python lub.py l06f.json bR=.2 sig=.06 Hb=.015 dt0=.002 grow_t=1.05 tend=5
l036	python lub.py l036.json bR=.2 sig=.036 Hb=.02 dt0=.004 grow_t=1.2 tend=4
l036f	python lub.py l036f.json bR=.2 sig=.036 Hb=.01 dt0=.001 grow_t=1.05 tend=4
l022	python lub.py l022.json bR=.2 sig=.022 Hb=.015 dt0=.0015 grow_t=1.2 tend=4
l022f	python lub.py l022f.json bR=.2 sig=.022 Hb=.0075 dt0=.0004 grow_t=1.05 tend=4
