ctl	python -W ignore ctl.py box_.1_push box_.01_spin soft_.1_100 sheet_.05_.1_100_push sheet_.05_.01_.02_push por_1e-2
t1	python -W ignore mjudge.py mform_fn 1 .37 .21 out.jsonl K2_box_gap_p1 T2c_free_p05 T7v_bent_gap_p03 S3_disc_inward C1_flat
t2	python -W ignore mjudge.py mform_fn .5 .37 .21 out.jsonl K2_box_gap_p1 T2c_free_p05 T7v_bent_gap_p03 S3_disc_inward C1_flat
