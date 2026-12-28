g00	python -W ignore srun.py 1 out.jsonl T2c_free_p05 T2c_closed_p05 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g01	python -W ignore srun.py 1 out.jsonl X_c_p01 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g02	python -W ignore srun.py 1 out.jsonl X_v_p01 X_v_p01_gap -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g03	python -W ignore srun.py 1 out.jsonl T4v_p05_gap_p03 T4c_p05_gap_p1 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g04	python -W ignore srun.py 1 out.jsonl T5c_lies_p05 T5v_lies_p2 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g05	python -W ignore srun.py 1 out.jsonl sf_lens_28_.07_1 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g06	python -W ignore srun.py 1 out.jsonl sf_lens_42_.07_1 sf_lens_56_.07_1 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g07	python -W ignore srun.py 1 out.jsonl sf_two_341_1_1e5 sf_two_340_1_1e6 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35 mform_sf,tip=0,nk=5,D=.35,ridge=1e-12 mform_sf,tip=0,nk=5,D=.35,ridge=1e-14
g08	python -W ignore srun.py 1 out.jsonl J1_soft_stiff J2_soft_rigid -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g09	python -W ignore srun.py 1 out.jsonl J4_squeezed_stiff J3_soft_porous -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g10	python -W ignore srun.py 1 out.jsonl C1_flat C2_corner -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g11	python -W ignore srun.py 1 out.jsonl C3_gap_p01 T3v_p2_gap_p01 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g12	python -W ignore srun.py 1 out.jsonl K2_box_gap_p01 K2_box_gap_p001 K1_disc_gap_p01 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g13	python -W ignore srun.py 1 out.jsonl M_1e6 M_1e0 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g14	python -W ignore srun.py 1 out.jsonl S3_disc_inward S5_bent_flat -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g15	python -W ignore srun.py 1 out.jsonl T7v_bent_gap_p03 T7c_bent_gap_p1 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g16	python -W ignore srun.py 1 out.jsonl sf_pair_0 sf_pair_0_c sf_floor_0_c sf_three_0 sf_pair_1e-3_c sf_pair_1e-3 -- mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g17	python -W ignore srun.py 1 out.jsonl wavy_60_c -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
g18	python -W ignore srun.py 1 out.jsonl T2c_free_p2 T1c_free_1 -- mform_srf mform_sf,tip=0,nk=5 mform_sf,tip=0,nk=5,D=.35
