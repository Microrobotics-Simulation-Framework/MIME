rev	timeout 900 python strrest.py rev
far	timeout 900 python strrest.py far
pair	timeout 900 python strrest.py pair
fb	python cnt.py FADE sweep-box-x FLAGSHIP cell=.5 places=2; python cnt.py FADE2 sweep-box-x FLAGSHIP cell=1 places=3
ft	python cnt.py FADE sweep-box-t FLAGSHIP cell=1 places=5; python cnt.py ADD sweep-box-t FLAGSHIP cell=1 places=5; python cnt.py ADD sweep-box-t FLAGSHIP cell=.5 places=5
