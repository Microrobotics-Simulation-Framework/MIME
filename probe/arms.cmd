a00	python -W ignore scrun.py 1 .37,.21 out.jsonl scs:1798468177:V_hull_inward scs:1798468177:H_c_lies scs:1798468177:P_sheet fresh:1798468177:S_resists fresh:1798468177:P_gap -- mform_sf
a01	python -W ignore scrun.py 1 .37,.21 out.jsonl scs:1798468177:V_tip_inward scs:1798468177:H_wave scs:1798468177:Q_near fresh:1798468177:S_pair_closed fresh:1798468177:P_lies -- mform_sf
a02	python -W ignore scrun.py 1 .37,.21 out.jsonl scs:1798468177:V_oval_corner scs:1798468177:H_c_wave scs:1798468177:Q_thick fresh:1798468177:T_v_free fresh:1798468177:Q_slot -- mform_sf
a03	python -W ignore scrun.py 1 .37,.21 out.jsonl scs:1798468177:V_lies scs:1798468177:H_edge scs:1798468177:Q_body fresh:1798468177:T_c_free fresh:1798468177:Q_soft -- mform_sf
a04	python -W ignore scrun.py 1 .37,.21 out.jsonl scs:1798468177:V_on_stiff scs:1798468177:H_pair scs:1798468177:M_near_a fresh:1798468177:T_v_gap1 fresh:1798468177:J_soft_stiff -- mform_sf
a05	python -W ignore scrun.py 1 .37,.21 out.jsonl scs:1798468177:V_side_by_side scs:1798468177:J_cross scs:1798468177:M_near_b fresh:1798468177:T_v_gap2 fresh:1798468177:J_soft_rigid -- mform_sf
v0	python -W ignore scrun.py 1 .37,.21 out.jsonl scs:1798468177:G_face scs:1798468177:G_near scs:1798468177:H_v_lies scs:1798468177:J_on_wall scs:1798468177:H_c_lies -- mform_sf mform_sf0
v1	python -W ignore scrun.py 0.5 .37,.21 out.jsonl fresh:1798468177:Q_slot -- mform_sf mform_sf0
