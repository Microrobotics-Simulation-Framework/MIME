dfa	python -W ignore run.py dfloor-.3 dfloor-.1 dfloor-.03 dfloor-.01 dfloor-.003 dfloor-.01,cell=.5
dda	python -W ignore run.py discs-.3 discs-.1 discs-.03
ddb	python -W ignore run.py discs-.01 discs-.003 sdisc-.03-30 sdisc-.003-30
baa	python -W ignore run.py bars-.02 bars-.006
bab	python -W ignore run.py bars-.002 bars-.006,missed=0
roa	python -W ignore run.py rotor-1e6 rotor-100 rotor-1e4
rob	python -W ignore run.py rotor-100,hb=.25 rotor-1e4,hb=.25
roc	python -W ignore run.py rotor-1e4,cell=.5
bea	python -W ignore run.py bent-2-.3-100-1 bent-2-.3-1e4-1 bent-2-.3-1e6-1
beb	python -W ignore run.py bent-4-.1-100-1 bent-4-.1-1e4-1 bent-4-.1-1e6-1
bec	python -W ignore run.py bent-4-.1-1e4-1,cell=.5
bed	python -W ignore run.py bent-5.6-.1-1e4-1 bent-5.6-.1-1e4-1,parts=5
bee	python -W ignore run.py bent-5.6-.1-100-1 bent-5.6-.1-100-1,parts=5
haa	python -W ignore run.py hair-.4-.2-1e4 hair-.4-.2-1e4,parts=3 hair-.4-.2-1e4,parts=5
hab	python -W ignore run.py hair-.2-.2-1e4 hair-.2-.2-1e4,parts=3 hair-.2-.2-1e4,parts=5
hac	python -W ignore run.py hair-.4-.2-100 hair-.4-.2-100,parts=3 hair-.2-.2-100 hair-.2-.2-100,parts=3
had	python -W ignore run.py hair-.4-.2-1e4,cell=.5,parts=3
mia	python -W ignore run.py mid-.03-30 mid-.01-30 mid-.003-30
mib	python -W ignore run.py mid-.03-1000 mid-.01-1000 mid-.003-1000
