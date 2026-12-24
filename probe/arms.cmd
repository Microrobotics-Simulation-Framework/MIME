a_tight	python -B kick.py out/a_tight_d.002.json dt=.002 n=22  both=1 && python -B kick.py out/a_tight_d.001.json dt=.001 n=40  both=1
a_o6	python -B kick.py out/a_o6_d.002.json dt=.002 n=22 ng=6 both=1 && python -B kick.py out/a_o6_d.001.json dt=.001 n=40 ng=6 both=1
a_o12	python -B kick.py out/a_o12_d.002.json dt=.002 n=22 ng=12 both=1 && python -B kick.py out/a_o12_d.001.json dt=.001 n=40 ng=12 both=1
a_r1e5	python -B kick.py out/a_r1e5_d.002.json dt=.002 n=22 r=1e5 both=1 && python -B kick.py out/a_r1e5_d.001.json dt=.001 n=40 r=1e5 both=1
a_r1e6	python -B kick.py out/a_r1e6_d.002.json dt=.002 n=22 r=1e6 both=1 && python -B kick.py out/a_r1e6_d.001.json dt=.001 n=40 r=1e6 both=1
a_r1e8	python -B kick.py out/a_r1e8_d.002.json dt=.002 n=22 r=1e8 both=1 && python -B kick.py out/a_r1e8_d.001.json dt=.001 n=40 r=1e8 both=1
a_dir	python -B kick.py out/a_dir_d.002.json dt=.002 n=22 direct=1 && python -B kick.py out/a_dir_d.001.json dt=.001 n=40 direct=1
a_t8	python -B kick.py out/a_t8_d.002.json dt=.002 n=22 qtol=1e-8 both=1 && python -B kick.py out/a_t8_d.001.json dt=.001 n=40 qtol=1e-8 both=1
a_s13	python -B kick.py out/a_s13_d.002.json dt=.002 n=22 stop=1e-13 both=1 && python -B kick.py out/a_s13_d.001.json dt=.001 n=40 stop=1e-13 both=1
a_loose	python -B kick.py out/a_loose_d.002.json dt=.002 n=22 qtol=1e-4 ng=6 r=1e6 stop=1e-9 direct=1 && python -B kick.py out/a_loose_d.001.json dt=.001 n=40 qtol=1e-4 ng=6 r=1e6 stop=1e-9 direct=1
a_loosei	python -B kick.py out/a_loosei_d.002.json dt=.002 n=22 qtol=1e-4 ng=6 r=1e6 stop=1e-9 both=1 && python -B kick.py out/a_loosei_d.001.json dt=.001 n=40 qtol=1e-4 ng=6 r=1e6 stop=1e-9 both=1
a_clean	python -B kick.py out/a_clean_d.002.json dt=.002 n=22 ng=6 r=1e6 stop=1e-9 direct=1 && python -B kick.py out/a_clean_d.001.json dt=.001 n=40 ng=6 r=1e6 stop=1e-9 direct=1
a_cleani4	python -B kick.py out/a_cleani4_d.002.json dt=.002 n=22 ng=6 r=1e4 stop=1e-9 both=1 && python -B kick.py out/a_cleani4_d.001.json dt=.001 n=40 ng=6 r=1e4 stop=1e-9 both=1
a_cleani6	python -B kick.py out/a_cleani6_d.002.json dt=.002 n=22 ng=6 r=1e6 stop=1e-9 both=1 && python -B kick.py out/a_cleani6_d.001.json dt=.001 n=40 ng=6 r=1e6 stop=1e-9 both=1
b_tight	python -B kick.py out/a_tight_d.0005.json dt=.0005 n=78  both=1
b_dir	python -B kick.py out/a_dir_d.0005.json dt=.0005 n=78 direct=1
b_r1e6	python -B kick.py out/a_r1e6_d.0005.json dt=.0005 n=78 r=1e6 both=1
b_t8	python -B kick.py out/a_t8_d.0005.json dt=.0005 n=78 qtol=1e-8 both=1
b_clean	python -B kick.py out/a_clean_d.0005.json dt=.0005 n=78 ng=6 r=1e6 stop=1e-9 direct=1
