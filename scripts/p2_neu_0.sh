. /tmp/venv/bin/activate
cd /home/user/workspace/repo
python -m tinker_cookbook.recipes.math_rl.train env=gsm8k model_name=thinkingmachines/Inkling-2-Mini renderer_name=tml_v0 seed=0 group_size=4 groups_per_batch=32 learning_rate=5e-5 lora_rank=32 max_tokens=1024 max_steps=20 eval_every=0 save_every=0 log_path=results/plan2/neu_s0 behavior_if_log_dir_exists=raise
