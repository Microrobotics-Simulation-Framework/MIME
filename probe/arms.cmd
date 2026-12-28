t1	python -W ignore srun.py 1 out.jsonl sf_pair_0 sf_pair_0_c sf_pair_1e-2 sf_pair_1e-3 sf_floor_0 sf_floor_0_c sf_three_0 sf_floor_1e-2 -- mform_sf
t2	python -W ignore srun.py .5 out.jsonl sf_pair_0 sf_pair_0_c K2_box_gap_p01 K2_box_gap_p001 Q1_slot_p3 -- mform_sf
t3	python -W ignore srun.py .5 out.jsonl X_c_p01 -- mform_sf,chk=0
t4	python -W ignore srun.py .5 out.jsonl wavy_60_c -- mform_sf,chk=0
t5	python -W ignore srun.py 1 out.jsonl sf_lens_42_.07_1 sf_lens_56_.07_1 T2c_closed_p05 -- mform_sf
h1	python -W ignore dense.py mform_sf out.jsonl hst:610
h2	python -W ignore dense.py mform_sf out.jsonl hst:611
h3	python -W ignore dense.py mform_sf out.jsonl hst:614
