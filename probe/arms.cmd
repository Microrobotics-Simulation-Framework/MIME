t0	python -W ignore brick.py scenes3/box3.json p=3 first=.5 ratio=5; python -W ignore brick.py scenes3/box3.json p=4 first=2 ratio=8; python -W ignore brick.py scenes3/box3.json p=3 first=2 ratio=5
t1	python -W ignore soft3.py scenes3/box3.json half=0 ne=4000/7000/11000
t2	python -W ignore soft3.py scenes3/box3.json half=0 ne=5000/7000/11000 edge=.05
t3	python -W ignore soft3.py scenes3/box3.json half=0 ne=8000/11000 edge=.025
t4	python -W ignore soft3.py scenes3/box3.json half=0 ne=11000/20000/30000 edge=.05 k=2
t5	python -W ignore soft3.py scenes3/cant-10000-0.json ne=6000/11000 edge=.05
t6	python -W ignore brick.py scenes3/box3-1000.json scenes3/turn3-1000.json p=3 tet=.7,.05,.25,.4
t7	python -W ignore brick.py scenes3/box3-1000.json scenes3/turn3-1000.json p=3 tet=.7,.02,.2,.4
t8	python -W ignore brick.py scenes3/turn3-1000.json p=3 first=.5 ratio=4; python -W ignore brick.py scenes3/turn3-1000.json p=4 first=1 ratio=8
t9	python -W ignore brick.py scenes3/box3-100.json scenes3/turn3-100.json p=3 first=.3 ratio=5
t10	python -W ignore brick.py scenes3/box3-100.json scenes3/turn3-100.json p=3 first=.15 ratio=4
t11	python -W ignore brick.py scenes3/box3-100.json scenes3/turn3-100.json p=4 first=.3 ratio=8
t12	python -W ignore brick.py scenes3/box3-1000.json p=3 first=1 ratio=5 pts=5; python -W ignore brick.py scenes3/box3-1000.json p=3 first=1 ratio=5 lines=0; python -W ignore brick.py scenes3/box3-dense.json p=3 first=.3 ratio=5
