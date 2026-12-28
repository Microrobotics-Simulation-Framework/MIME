a0	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl S1_disc_flat S6_bent_inward T2v_free_p2 T3v_p2_gap_p3 T4c_p05_gap_p1 M_1e-2 M_1e4 P2_lies J1_soft_stiff C1_flat K1_disc_gap_p01
b0	python -W ignore mjudge.py mform_r6arc 1 .07 .63 out.jsonl S1_disc_flat S6_bent_inward T2v_free_p2 T3v_p2_gap_p3 T4c_p05_gap_p1 M_1e-2 M_1e4 P2_lies J1_soft_stiff C1_flat K1_disc_gap_p01
a1	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl S2_disc_corner S7_pair_closed T2c_free_p2 T3v_p2_gap_p1 T5v_lies_p2 M_1e-1 M_1e6 Q1_slot_p3 J2_soft_rigid C2_corner K2_box_gap_p01
b1	python -W ignore mjudge.py mform_r6arc 1 .07 .63 out.jsonl S2_disc_corner S7_pair_closed T2c_free_p2 T3v_p2_gap_p1 T5v_lies_p2 M_1e-1 M_1e6 Q1_slot_p3 J2_soft_rigid C2_corner K2_box_gap_p01
a2	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl S3_disc_inward S8_bar_resists T2v_free_p05 T3v_p2_gap_p03 T6v_edge_p2 M_1e0 P1_gap_1e1 Q1_slot_p05 J3_soft_porous C3_gap_p01 K1_disc_gap_p001
b2	python -W ignore mjudge.py mform_r6arc 1 .07 .63 out.jsonl S3_disc_inward S8_bar_resists T2v_free_p05 T3v_p2_gap_p03 T6v_edge_p2 M_1e0 P1_gap_1e1 Q1_slot_p05 J3_soft_porous C3_gap_p01 K1_disc_gap_p001
a3	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl S4_bar_flat T1v_free_1 T2c_free_p05 T3v_p2_gap_p01 T7v_bent_free M_1e1 P1_gap_1e3 Q2_disc_wall J4_squeezed_stiff K1_disc_gap_p1 K2_box_gap_p001
b3	python -W ignore mjudge.py mform_r6arc 1 .07 .63 out.jsonl S4_bar_flat T1v_free_1 T2c_free_p05 T3v_p2_gap_p01 T7v_bent_free M_1e1 P1_gap_1e3 Q2_disc_wall J4_squeezed_stiff K1_disc_gap_p1 K2_box_gap_p001
a4	python -W ignore mjudge.py mform_r6arc 1 .37 .21 out.jsonl S5_bent_flat T1c_free_1 T2c_closed_p05 T4v_p05_gap_p03 T7v_bent_gap_p03 M_1e2 P1_gap_1e5 Q3_soft_wall J5_stands_on_wall K2_box_gap_p1
b4	python -W ignore mjudge.py mform_r6arc 1 .07 .63 out.jsonl S5_bent_flat T1c_free_1 T2c_closed_p05 T4v_p05_gap_p03 T7v_bent_gap_p03 M_1e2 P1_gap_1e5 Q3_soft_wall J5_stands_on_wall K2_box_gap_p1
h0	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl S1_disc_flat T2c_free_p05 M_1e-1 Q3_soft_wall K1_disc_gap_p001
h1	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl S2_disc_corner T2c_closed_p05 M_1e0 J1_soft_stiff K2_box_gap_p001
h2	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl S3_disc_inward T3v_p2_gap_p3 M_1e1 J2_soft_rigid
h3	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl S4_bar_flat T3v_p2_gap_p1 M_1e2 J3_soft_porous
h4	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl S5_bent_flat T3v_p2_gap_p03 M_1e4 J4_squeezed_stiff
h5	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl S6_bent_inward T3v_p2_gap_p01 M_1e6 J5_stands_on_wall
h6	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl S7_pair_closed T4v_p05_gap_p03 P1_gap_1e1 C1_flat
h7	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl S8_bar_resists T4c_p05_gap_p1 P1_gap_1e3 C2_corner
h8	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl T1v_free_1 T5v_lies_p2 P1_gap_1e5 C3_gap_p01
h9	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl T1c_free_1 T6v_edge_p2 P2_lies K1_disc_gap_p1
h10	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl T2v_free_p2 T7v_bent_free Q1_slot_p3 K2_box_gap_p1
h11	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl T2c_free_p2 T7v_bent_gap_p03 Q1_slot_p05 K1_disc_gap_p01
h12	python -W ignore mjudge.py mform_r6arc .5 .37 .21 out.jsonl T2v_free_p05 M_1e-2 Q2_disc_wall K2_box_gap_p01
e	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl egg_160
l	python -W ignore arcrun.py mform_r6arc 1 .37 .21 out.jsonl lens_160
