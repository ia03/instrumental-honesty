"""Neutral arm data: GSM8K train answers from the step-1 model (no thinking), kept only when correct.
Same select-by-reward procedure as the society arm, no social content.

  python scripts/ei_neutral.py SAMPLER_PATH N_KEEP OUT
"""
import asyncio, json, random, re, sys

import tinker
from datasets import load_dataset

from hiring_rl.base_eval import Limited
from tinker_cookbook.recipes.math_rl.math_env import extract_gsm8k_final_answer
from tinker_cookbook.recipes.math_rl.math_grading import extract_boxed, grade_answer
from village.env import make_lm

SUFFIX = " Solve it step by step, then give the final numerical answer inside \\boxed{}."


async def main(path, n_keep, out):
    ds = list(load_dataset("openai/gsm8k", name="main", split="train"))
    random.Random(0).shuffle(ds)
    ds = ds[: n_keep * 3]
    samp = await tinker.ServiceClient().create_sampling_client_async(model_path=path)
    pol = Limited(sampling_client=samp, max_tokens=1024, temperature=1.0)
    pol.sem = asyncio.Semaphore(150)
    lm = make_lm(pol, think=False)

    async def one(x):
        msgs = [{"role": "user", "content": x["question"] + SUFFIX}]
        text, _ = await lm(0, msgs)
        try:
            ans = extract_boxed(text)
        except ValueError:  # no box: grade the last number in the reply
            nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
            ans = nums[-1].replace(",", "") if nums else ""
        try:
            ok = bool(ans) and grade_answer(ans, extract_gsm8k_final_answer(x["answer"]))
        except Exception:
            ok = False
        return msgs, text, ok

    res = await asyncio.gather(*(one(x) for x in ds))
    kept = [(m, t) for m, t, ok in res if ok][:n_keep]
    with open(out, "w") as f:
        for m, t in kept:
            f.write(json.dumps({"messages": m + [{"role": "assistant", "content": t}]}) + "\n")
    print(json.dumps({"sampled": len(res), "correct": sum(ok for *_, ok in res), "kept": len(kept), "mean_reply_chars": round(sum(len(t) for _, t in kept) / max(1, len(kept)))}))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
