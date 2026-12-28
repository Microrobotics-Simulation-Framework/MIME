gf20	python att.py out/gf20.json c=1.805,2.07,1.9 dts=.02*20
gc20	python att.py out/gc20.json c=1.805,2.07,1.9 dts=.02*20 carry=1
gs20	python att.py out/gs20.json c=1.805,2.07,1.9 dts=.02*20 org=.4,0,0
gf10	python att.py out/gf10.json c=1.905,2.07,1.9 dts=.01*20
gc10	python att.py out/gc10.json c=1.905,2.07,1.9 dts=.01*20 carry=1
gs10	python att.py out/gs10.json c=1.905,2.07,1.9 dts=.01*20 org=.4,0,0
gf05	python att.py out/gf05.json c=1.9525,2.07,1.9 dts=.005*20
gc05	python att.py out/gc05.json c=1.9525,2.07,1.9 dts=.005*20 carry=1
gs05	python att.py out/gs05.json c=1.9525,2.07,1.9 dts=.005*20 org=.4,0,0
gf01	python att.py out/gf01.json c=1.9905,2.07,1.9 dts=.001*20
gc01	python att.py out/gc01.json c=1.9905,2.07,1.9 dts=.001*20 carry=1
gs01	python att.py out/gs01.json c=1.9905,2.07,1.9 dts=.001*20 org=.4,0,0
l1	python att.py out/l1.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest rho=1 dts=.1*47 sched=.125_.25_.375_.5_.625_.75_.875_1*12_.875_.75_.625_.5_.375_.25_.125_0*9_-.125_-.25_-.375_-.5_-.625_-.75_-.875_-1*5
l3	python att.py out/l3.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest rho=100 dts=.1*47 sched=.125_.25_.375_.5_.625_.75_.875_1*12_.875_.75_.625_.5_.375_.25_.125_0*9_-.125_-.25_-.375_-.5_-.625_-.75_-.875_-1*5
l5	python att.py out/l5.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest rho=1000 dts=.01*47 sched=.125_.25_.375_.5_.625_.75_.875_1*12_.875_.75_.625_.5_.375_.25_.125_0*9_-.125_-.25_-.375_-.5_-.625_-.75_-.875_-1*5
d1	python att.py out/d1.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest rho=1000 dts=.1*8_.001*8_.1*4
d2	python att.py out/d2.json room=ball:2,2,2:2 body=ball:1 c=2,2,2 org=.13,.21,.34 v=0,0,0 om=0,0,1 start=rest rho=1000 dts=.001*8_.1*4_.001*8
q1	python att.py out/q1.json do=rest k2=200,224,226,300,3300,3450 org=.13,.21,.34 ns=0,9
q2	python att.py out/q2.json do=rest k2=200,226 org=.13,.21,.34 ns=11
r1	python att.py out/r1.json do=rest k2=0,100000 org=.13,.21,.34 rs=1e-15,1e-14,1e-13,1e-12,1e-11
e1	python att.py out/e1.json do=rest k2=0,10000 orgs=-.26,-.26,-.26_-.2501,-.2501,-.2501_-.250001,-.250001,-.250001_-.25000001,-.25000001,-.25000001_-.25,-.25,-.25
