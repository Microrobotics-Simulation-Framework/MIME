ct	python cnt.py C sweep-box-t FLAGSHIP cell=1 most=1000
bt	python cnt.py B sweep-box-t FLAGSHIP cell=1 most=1000
st	python cnt.py STR sweep-box-t FLAGSHIP cell=1 most=1000
dup	python cnt.py B sweep-disc-x FLAGSHIP cell=1 at=0 most=5000; python cnt.py B sweep-disc-x FLAGSHIP cell=1 at=0 most=5000 fault=dup
lift	python cnt.py C sweep-disc-x FLAGSHIP cell=1 at=0 most=1000 lift=.01; python cnt.py B sweep-disc-x FLAGSHIP cell=1 at=0 most=1000 lift=.01; python cnt.py B sweep-disc-x FLAGSHIP cell=1 at=0 most=1000 lift=100
rest	python cnt.py C sweep-box-x REST cell=1 at=0 most=5000; python cnt.py B sweep-box-x REST cell=1 at=0 most=5000; python cnt.py STR sweep-box-x REST cell=1 at=0 most=5000
str1	python silent.py STR
str2	python silent.py STR more
