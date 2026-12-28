r1	python -W ignore scpath.py mform_sf 1 out.jsonl path:1798468177:close_rr path:1798468177:slide_rr path:1798468177:tilt_rr path:1798468177:calm_rr
r2	python -W ignore scpath.py mform_sf 0.5 out.jsonl path:1798468177:close_rr path:1798468177:slide_rr path:1798468177:tilt_rr
x3	python -W ignore scpath.py mform_sf .25 out.jsonl scx:side_.01_r_300 scx:side_.005_r_600
x4	python -W ignore scpath.py mform_sf 1 out.jsonl scx:side_.005_r_600 scx:side_.02_r_600 ; python -W ignore scpath.py mform_sf .5 out.jsonl scx:side_.005_r_600 scx:side_.02_r_600
