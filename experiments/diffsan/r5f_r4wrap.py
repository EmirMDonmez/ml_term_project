"""Round 5 task F: run the unchanged r4_eval.py with its progress.log tag 'r4:<x>' rewritten to 'r5:<x>'
(r4_eval hard-codes the 'r4:' prefix; round-5 lines must be tagged [r5:...]).  Nothing else is changed.
usage: r5f_r4wrap.py <r4_eval.py args>"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diffusion  # noqa: E402

_orig = diffusion.log_progress


def log_progress(msg, tag="taskC"):
    if tag.startswith("r4:"):
        tag = "r5:" + tag[3:]
    return _orig(msg, tag=tag)


diffusion.log_progress = log_progress
sys.argv = [os.path.join(HERE, "r4_eval.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
