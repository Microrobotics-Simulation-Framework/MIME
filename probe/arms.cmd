Cr	python run.py d-CS1r.json scene=S carry=.5/.5/.5 ; python run.py d-Cm1r.json scene=m carry=.5/.5/.5 ; python run.py d-Cm2r.json scene=m h=.66666666667 carry=.5/.5/.5
Cr3	python run.py d-Cm3r.json scene=m h=.5 n=4 big=22000 carry=.5/.5/.5
Cd	python run.py d-Cm1d.json scene=m al=4e4 n=4 carry=.5/.5/.5 ; python run.py d-Cm2d.json scene=m h=.66666666667 al=4e4 n=4 carry=.5/.5/.5
Cp	python run.py d-CP1r.json scene=P n=4 carry=.5/.5/.5
A6	python run.py d-phA.6.json scene=S al=2e4 n=4 shift=.6/0/0 loads=0
C6	python run.py d-phC.6.json scene=S al=2e4 n=4 shift=.6/0/0 loads=0 carry=.5/.5/.5
A62	python run.py d-phA.62.json scene=S al=2e4 n=4 shift=.62/0/0 loads=0
C62	python run.py d-phC.62.json scene=S al=2e4 n=4 shift=.62/0/0 loads=0 carry=.5/.5/.5
A7	python run.py d-phA.7.json scene=S al=2e4 n=4 shift=.7/0/0 loads=0
C7	python run.py d-phC.7.json scene=S al=2e4 n=4 shift=.7/0/0 loads=0 carry=.5/.5/.5
A9	python run.py d-phA.9.json scene=S al=2e4 n=4 shift=.9/0/0 loads=0
C9	python run.py d-phC.9.json scene=S al=2e4 n=4 shift=.9/0/0 loads=0 carry=.5/.5/.5
A1b	python run.py d-phA1.1.json scene=S al=2e4 n=4 shift=1.1/0/0 loads=0
C1b	python run.py d-phC1.1.json scene=S al=2e4 n=4 shift=1.1/0/0 loads=0 carry=.5/.5/.5
A35	python run.py d-phA1.35.json scene=S al=2e4 n=4 shift=1.35/0/0 loads=0
C35	python run.py d-phC1.35.json scene=S al=2e4 n=4 shift=1.35/0/0 loads=0 carry=.5/.5/.5
G6	python run.py d-phG.6.json scene=S al=2e4 n=3 shift=.6/0/0 loads=0 carry=.5/.5/.5 fields=chi+layf direct=cg
G7	python run.py d-phG.7.json scene=S al=2e4 n=3 shift=.7/0/0 loads=0 carry=.5/.5/.5 fields=chi+layf direct=cg
G1b	python run.py d-phG1.1.json scene=S al=2e4 n=3 shift=1.1/0/0 loads=0 carry=.5/.5/.5 fields=chi+layf direct=cg
