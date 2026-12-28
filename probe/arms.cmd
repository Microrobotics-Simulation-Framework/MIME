o0	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl S1_disc_flat S2_disc_corner S3_disc_inward S4_bar_flat
o1	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl S5_bent_flat S6_bent_inward S7_pair_closed S8_bar_resists
o2	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl T1v_free_1 T1c_free_1 T2v_free_p2 T2c_free_p2
o3	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl T2v_free_p05 T2c_free_p05 T2c_closed_p05 T3v_p2_gap_p3
o4	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl T3v_p2_gap_p1 T3v_p2_gap_p03 T3v_p2_gap_p01 T4v_p05_gap_p03
o5	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl T4c_p05_gap_p1 T5v_lies_p2 T5c_lies_p05 T6v_edge_p2
o6	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl T7v_bent_free T7v_bent_gap_p03 T7c_bent_gap_p1 M_1e-2
o7	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl M_1e-1 M_1e0 M_1e1 M_1e2
o8	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl M_1e4 M_1e6 P1_gap_1e1 P1_gap_1e3
o9	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl P1_gap_1e5 P2_lies Q1_slot_p3 Q1_slot_p05
o10	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl Q2_disc_wall Q3_soft_wall J1_soft_stiff J2_soft_rigid
o11	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl J3_soft_porous J4_squeezed_stiff J5_stands_on_wall C1_flat
o12	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl C2_corner C3_gap_p01 K1_disc_gap_p1 K2_box_gap_p1
o13	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl K1_disc_gap_p01 K2_box_gap_p01 K1_disc_gap_p001 K2_box_gap_p001
c1	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl cut_0.2 cut_0.1 cut_0.03 cut_0.01
c2	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl cut_0.003 cut_0.001 cut_0.0001 cut_0
l1	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl lens_8 lens_16 lens_32
w1	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl wavy_8 wavy_16 wavy_32
e1	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl egg_8 egg_16 egg_32
r1	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl rolled_16
r2	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl rolled_32
g1	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl lens_16_g0.05 wavy_16_g0.05 egg_32_g0.05
mA1	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl march:A1_shrink_inward
mB1	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl march:B1_rigid_carried
mB2	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl march:B2_soft_carried
mB3	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl march:B3_sheet_by_wall
mD1	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl march:D1_left_alone
mE1	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl march:E1_small_moves
