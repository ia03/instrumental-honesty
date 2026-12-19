"""Run a module with tinker-cookbook saving one checkpoint kind only: sampler weights by default (no 50 GB
optimizer state for Inkling-2-Small), or CKPT_KIND=state for a run whose weights later runs load.
Runs launched with sampler-only saves can't resume. usage: python scripts/sampler_only.py MODULE ARGS..."""
import os, runpy, sys
from tinker_cookbook import checkpoint_utils as cu
_orig = cu.save_checkpoint_async
async def _sampler_only(*a, kind="state", **k):
    return await _orig(*a, kind=os.environ.get("CKPT_KIND", "sampler"), **k)
cu.save_checkpoint_async = _sampler_only
mod = sys.argv[1]
sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__", alter_sys=True)
