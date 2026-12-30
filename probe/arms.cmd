u0	python -W ignore brick.py scenes3/midbox.json p=3 first=.5 ratio=5; python -W ignore brick.py scenes3/midbox.json p=4 first=2 ratio=8; python -W ignore brick.py scenes3/midbox.json p=3 first=2 ratio=5
u1	python -W ignore brick.py scenes3/midbox-300.json p=3 first=.1 ratio=5; python -W ignore brick.py scenes3/midbox-300.json p=4 first=.3 ratio=8; python -W ignore brick.py scenes3/midbox-300.json p=3 first=.3 ratio=5
u2	python -W ignore soft3.py scenes3/midbox.json scenes3/midbox-300.json
u3	python -W ignore soft3.py scenes3/cut-midbox.json
u4	python -W ignore soft3.py scenes3/cut-midbox-300.json
u5	python -W ignore soft3.py scenes3/midbox.json scenes3/midbox-300.json half=0
u6	python -W ignore soft3.py scenes3/cut-midbox.json half=0 ne=4000/7000/11000
