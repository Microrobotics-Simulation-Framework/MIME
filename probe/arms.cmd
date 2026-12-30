o-along-f	python -W ignore slide.py old kind=along al=flag && python -W ignore slide.py ref kind=along al=flag
o-along-h	python -W ignore slide.py old kind=along al=hard && python -W ignore slide.py ref kind=along al=hard
o-tilt-f	python -W ignore slide.py old kind=tilt al=flag && python -W ignore slide.py ref kind=tilt al=flag
o-tilt-h	python -W ignore slide.py old kind=tilt al=hard && python -W ignore slide.py ref kind=tilt al=hard
o-across-f	python -W ignore slide.py old kind=across al=flag && python -W ignore slide.py ref kind=across al=flag
o-across-h	python -W ignore slide.py old kind=across al=hard && python -W ignore slide.py ref kind=across al=hard
o-low-f	python -W ignore slide.py old kind=along gap=.02 al=flag && python -W ignore slide.py ref kind=along gap=.02 al=flag
o-low-h	python -W ignore slide.py old kind=along gap=.02 al=hard && python -W ignore slide.py ref kind=along gap=.02 al=hard
o-disc	python -W ignore slide.py old kind=disc al=flag && python -W ignore slide.py ref kind=disc al=flag && python -W ignore slide.py old kind=disc al=hard && python -W ignore slide.py ref kind=disc al=hard
o-zero	python -W ignore slide.py ref kind=along && python -W ignore slide.py ref kind=tilt && python -W ignore slide.py ref kind=across && python -W ignore slide.py ref kind=along gap=.02 && python -W ignore slide.py sweep form=str kind=along n=16 nq=10 && python -W ignore slide.py sweep form=str kind=tilt n=16 nq=10 && python -W ignore slide.py sweep form=1c kind=tilt n=16 ng=12
