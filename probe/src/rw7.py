"""rw5.py with form Z:gam = Y with its face ties by the dry share (rw6.py's F). Arguments as rw5.py."""
import runpy
import rw2
import rw6
import inspect
import rw5

src = inspect.getsource(rw5.solve)
src = src.replace("form == 'Y'", "form in 'YZ'").replace("'V' if form in 'YZ' else form", "{'Y': 'V', 'Z': 'F'}.get(form, form)")
assert src.count("'Z': 'F'") == 2
exec(src, rw5.__dict__)
if __name__ == '__main__':
    main = inspect.getsource(rw5).split("if __name__ == '__main__':\n")[1]
    exec('if True:\n' + main, rw5.__dict__)
