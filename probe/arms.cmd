d1	python -W ignore snd.py 8301 80
d2	python -W ignore snd.py 8302 80
d3	python -W ignore snd.py 8303 80
d4	python -W ignore snd.py 8304 80
d5	python -W ignore snd.py 8301 40; python -W ignore snd.py 8301 80 euler
e0	python -W ignore pr2.py viscosity inertia inertia keep conduct given volume given - viscosity
e1	python -W ignore pr2.py viscosity conduct inertia volume conduct sieve volume sieve - inertia
e2	python -W ignore pr2.py viscosity keep inertia swell conduct drag volume drag - conduct
e3	python -W ignore pr2.py viscosity volume inertia given keep volume swell given - keep
e4	python -W ignore pr2.py viscosity swell inertia sieve keep swell swell sieve - volume
e5	python -W ignore pr2.py viscosity given inertia drag keep given swell drag - swell
e6	python -W ignore pr2.py viscosity sieve conduct keep keep sieve given sieve - given
e7	python -W ignore pr2.py viscosity drag conduct volume keep drag given drag - sieve
e8	python -W ignore pr2.py inertia conduct conduct swell volume swell sieve drag - drag
