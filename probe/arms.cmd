a1	python run.py filmfar film far && python run.py film1 film 0.1 && python run.py film2 film 0.01
a2	python run.py film3 film 0.001 && python run.py film4 film 0.0001 && python run.py film5 film 0.00001
a3	python run.py film3n4 film 0.001 32 4 4 && python run.py film4n4 film 0.0001 32 4 4 && python run.py film3f film 0.001 64 8 2
a4	python run.py lightfar_d light far 2 0.001 && python run.py lightfar_l light far 0.002 0.001 && python run.py lightfar_l1 light far 0.002 0.1 && python run.py lightgap_d light 0.1 2 0.001 && python run.py lightgap_l light 0.1 0.002 0.001
a5	python run.py gradfar graded far && python run.py gradgap graded 0.01
a6	python run.py ord2 order 0.01 && python run.py ord3 order 0.001 && python run.py ordfar order far
a7	python run.py law16 f32law far 16 2 && python run.py law32 f32law far 32 4 && python run.py law64 f32law far 64 8 && python run.py law128 f32law far 128 16 && python run.py law32g f32law 0.01 32 4 && python run.py law64g f32law 0.01 64 8 && python run.py law128g f32law 0.01 128 16
a8	python run.py con2 contact 0.01 1e-2 && python run.py con4 contact 0.01 1e-4 && python run.py con6 contact 0.01 1e-6 && python run.py con8 contact 0.01 1e-8
