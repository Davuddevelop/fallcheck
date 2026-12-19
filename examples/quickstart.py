# Runs the whole example on Windows, macOS or Linux: checks the pre-trained policy on the example robot, then opens the report.
#   python examples/quickstart.py            (add --no-open to skip opening the browser)
import os
import sys
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":                      # needed: fallcheck starts worker processes
    os.chdir(ROOT)
    from fallcheck.cli import main
    code = main(["run", "--model", "examples/quadruped.xml", "--policy", "examples/policy.onnx",
                 "--obs", "examples/obs.yaml", "--runs", "300", "--out", "fallcheck_out"])
    if code == 0 and "--no-open" not in sys.argv:
        webbrowser.open("file://" + os.path.abspath("fallcheck_out/report.html").replace("\\", "/"))
    sys.exit(code)
