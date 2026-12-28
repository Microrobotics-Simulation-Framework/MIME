r1	python -W ignore scpath.py mform_sf 1 out.jsonl path:1798468177:close_rr path:1798468177:slide_rr path:1798468177:tilt_rr path:1798468177:calm_rr
r2	python -W ignore scpath.py mform_sf 0.5 out.jsonl path:1798468177:close_rr path:1798468177:slide_rr path:1798468177:tilt_rr
x1	python -W ignore scpath.py mform_sf 1 out.jsonl scx:side_.01_r_300 scx:off_.01_r_300 scx:side_.002_r_300 scx:side_.01_r_30
x2	python -W ignore scpath.py mform_sf 0.5 out.jsonl scx:side_.01_r_300 scx:off_.01_r_300 scx:side_.002_r_300
j	python -W ignore scpath.py mform_sf 1 out.jsonl mv:1798468177:join
