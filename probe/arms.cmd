p0	python -W ignore soft3.py press-100-0.3-0 pl=.75
p1	python -W ignore soft3.py press-100-0.03-0 pl=.75
p2	python -W ignore soft3.py press-1-0.03-0 pl=.75
p3	python -W ignore soft3.py press-10000-0.03-0 pl=.75
p4	python -W ignore soft3.py press-10000-0.1-0 pl=.75
c1	python -W ignore soft3.py press-100-0.03-0 pl=.75 rule=H1 wit=30 tag=ctl_H_press-100-0.03
c2	python -W ignore soft3.py press-100-0.1-0 pl=.75 rule=H1 wit=30 tag=ctl_H_press-100-0.1
c3	python -W ignore soft3.py press-100-0.03-0 pl=.75 stiff=1e5 wit=30 tag=ctl_1e5_press-100-0.03
c4	python -W ignore soft3.py press-100-0.03-0 pl=.75 stiff=1e7 wit=30 tag=ctl_1e7_press-100-0.03
