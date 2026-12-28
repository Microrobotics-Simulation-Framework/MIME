"""run a script with form D: python d.py script.py args"""
import os, sys, runpy
os.environ["LEAN"] = "leand"; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
