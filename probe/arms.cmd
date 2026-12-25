G	python run2.py G cyl 0 10 && python run2.py G cylf 0 10 && python run2.py G caps 0 10 && python run2.py G capsA 0 10 && python run2.py G brev 0 10 && python run2.py G ball320 0 10 && python run2.py G torusA 0 10 && python run2.py G torusf 0 10 && python run2.py G barrel 0 10 && python run2.py G box 0 10 && python run2.py G ribbon 0 10 && python run2.py G barrel 10 60
TE_cyl_box	python run2.py T cyl 0 24 && python run2.py E cyl 25 50 && python run2.py T box 0 24 && python run2.py E box 25 50
TE_barrel_ribbon	python run2.py T barrel 0 24 && python run2.py E barrel 25 50 && python run2.py T ribbon 0 24 && python run2.py E ribbon 25 50
TE_brev_capsA	python run2.py T brev 0 24 && python run2.py E brev 25 50 && python run2.py T capsA 0 24 && python run2.py E capsA 25 50
T_cylf	python run2.py T cylf 0 24
E_cylf	python run2.py E cylf 25 50
T_caps	python run2.py T caps 0 24
E_caps	python run2.py E caps 25 50
T_ball320	python run2.py T ball320 0 24
E_ball320	python run2.py E ball320 25 50
T_torusA	python run2.py T torusA 0 24
E_torusA	python run2.py E torusA 25 50
T_torusf	python run2.py T torusf 0 24
E_torusf	python run2.py E torusf 25 50
