"""
Evaluation script for Algorithm Distillation (AD) on Meta-World.

This script evaluates a trained continuous-control policy on ML1 test tasks.

Usage:
    python evaluate.py --ckpt_dir ./runs/AD-ml1-push-v3-seed0
"""

from datetime import datetime
from functools import partial
from glob import glob
import argparse
import os

import torch
import os.path as path

from env import get_ml1_test_env_fns
from model import MODEL
from model.inference import prepare_for_inference
from utils import normalize_compiled_state_dict
from stable_baselines3.common.vec_env import DummyVecEnv
import numpy as np
from profiling.full_eval import add_arguments, evaluate_vector, select_evaluation_tasks

device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
CHECKPOINT_FORMAT = 'metaworld-sar-v1'


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir', type=str, required=True, help='Path to checkpoint directory')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--eval_timesteps', type=int, default=None, help='Evaluation timesteps (default: test_source_timesteps from config)')
    parser.add_argument('--use_best', action='store_true', help='Use best-model.pt when available')
    parser.add_argument('--deterministic', action='store_true', help='Use predicted actions without sampling noise')
    add_arguments(parser, checkpoint=True)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_arguments()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    ckpt_dir = args.ckpt_dir
    best_model_path = path.join(ckpt_dir, 'best-model.pt')
    ckpt_paths = sorted(glob(path.join(ckpt_dir, 'ckpt-*.pt')),
                        key=lambda name: int(path.basename(name)[5:-3]))
    if args.ckpt:
        ckpt_path = args.ckpt
    elif args.use_best and path.exists(best_model_path):
        ckpt_path = best_model_path
    elif ckpt_paths:
        ckpt_path = ckpt_paths[-1]
    else:
        raise ValueError('No checkpoint found.')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    config = ckpt['config']
    model_name = config['model']
    if ckpt.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f'{ckpt_path} uses the legacy packed-transition checkpoint format')
    print(f'Checkpoint loaded from {ckpt_path}')

    config['device'] = device

    model = MODEL[model_name](config)
    # Some checkpoints include obs/action bounds as buffers saved at save time;
    # allow extra keys and set the real spaces after env creation.
    model.load_state_dict(normalize_compiled_state_dict(ckpt['model']), strict=False)
    del ckpt
    prepare_for_inference(model, device)
    if args.deterministic:
        # Apply to both ordinary evaluation and the profiling entrypoint.
        model.evaluate_in_context = partial(model.evaluate_in_context, sample=False)
    print(f'Action sampling: {"disabled" if args.deterministic else "enabled"}')

    # Define environments for evaluation. Standalone evaluation uses all test tasks.
    test_envs = get_ml1_test_env_fns(config, max_envs_per_task=None)
    test_envs = select_evaluation_tasks(test_envs, args)

    envs = DummyVecEnv(test_envs)
    model.set_obs_space(envs.observation_space)
    model.set_action_space(envs.action_space)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    eval_timesteps = args.eval_timesteps if args.eval_timesteps else config['test_source_timesteps']

    if args.eval_output_dir:
        os.makedirs(args.eval_output_dir, exist_ok=True)

    start_time = datetime.now()
    print(f'Starting at {start_time}')
    print(f'Evaluating for {eval_timesteps} timesteps')
    print(f'Evaluating {len(test_envs)} test environments and 0 train environments')

    with torch.no_grad():
        if args.profile_output is not None:
            output = evaluate_vector(model, envs, eval_timesteps, args, ckpt_path)
        else:
            output = model.evaluate_in_context(vec_env=envs, eval_timesteps=eval_timesteps)

        test_rewards = output['reward_episode']

        if 'success' in output.keys():
            test_success = output['success']
        else:
            test_success = None

        save_path = path.join(args.eval_output_dir or ckpt_dir, 'eval_result.npy')
        success_save_path = path.join(args.eval_output_dir or ckpt_dir, 'eval_success.npy')

    end_time = datetime.now()
    print()
    print(f'Ended at {end_time}')
    print(f'Elapsed time: {end_time - start_time}')

    envs.close()

    # Save full results
    with open(save_path, 'wb') as f:
        np.save(f, output['reward_episode'])
    if test_success is not None:
        with open(success_save_path, 'wb') as f:
            np.save(f, test_success)

    print(f'\nResults saved to {save_path}')

    # Print summary statistics
    print('\n=== Test Environments ===')
    print(f'Mean reward per env: {test_rewards.mean(axis=1)}')
    print(f'Overall mean reward: {test_rewards.mean():.4f}')
    print(f'Std deviation: {test_rewards.std():.4f}')
    if test_success is not None:
        print(f'Success rate (max per env): {test_success.max(axis=1).mean():.4f}')
