# Step 2d: wait for one fine-tune to finish, then run the unseen tests on its weights. usage: step2d_test_after.sh RUN (e.g. a1)
cd /home/user/workspace/repo
r=$1; arm=${r:0:1}; s=${r:1:1}
while [ ! -f /tmp/once_sft_${r}_.finished ]; do sleep 20; done
p=$(tail -1 results/rep_p/sft2d_${arm}_s$s/checkpoints.jsonl | python3 -c "import json,sys;print(json.loads(sys.stdin.read())['sampler_path'])")
echo "$p"
bash scripts/heldout_small_ays_bargain.sh 2d_${arm}_s$s "$p"
