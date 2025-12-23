import os
import argparse
import yaml
import copy
import random
import numpy as np

# --------------------------
# Step 1: Parse args EARLY
# --------------------------
parser = argparse.ArgumentParser(description="ConditionalBBDM Trainer")
parser.add_argument('-c', '--config', type=str, default='', help='Path to the config file')
parser.add_argument('-s', '--seed', type=int, default=1234, help='Random seed')
parser.add_argument('-r', '--result_path', type=str, default='results', help="The directory to save results")
parser.add_argument('-t', '--train', action='store_true', default=False, help='train the model')
parser.add_argument('--sample_at_start', action='store_true', default=False, help='sample at start(for debug)')
parser.add_argument('--save_top', action='store_true', default=False, help="save top loss checkpoint")
parser.add_argument('--sample_to_eval', action='store_true', default=True, help='sample for evaluation')
parser.add_argument('--gpu_ids', type=str)
parser.add_argument('--port', type=str, default='auto')
parser.add_argument('--resume_model', type=str, default=None, help='model checkpoint')
parser.add_argument('--resume_optim', type=str, default=None, help='optimizer checkpoint')
parser.add_argument('--max_epoch', type=int, default=None, help='optimizer checkpoint')
parser.add_argument('--max_steps', type=int, default=None, help='optimizer checkpoint')

# ===== SB CHANGE START =====
# New flag to indicate SB-finetuning stage
parser.add_argument('--sb_finetune', action='store_true', default=False,
                    help='Enable SB finetuning mode (loads checkpoint but resets training counters)')
# ===== SB CHANGE END =====

args, unknown = parser.parse_known_args()

# --------------------------
# Step 2: Handle --gpu_ids
# --------------------------
if args.gpu_ids.lower() == "all":
    import torch
    args.gpu_ids = ",".join(str(i) for i in range(torch.cuda.device_count()))

if args.gpu_ids != "-1":
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids

# --------------------------
# Step 3: Import torch AFTER setting visible GPUs
# --------------------------
import torch
import torch.multiprocessing as mp
import torch.distributed as dist

from utils import dict2namespace, namespace2dict, get_runner

# --------------------------
# Step 4: Random seed setup
# --------------------------
def set_random_seed(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --------------------------
# Step 5: Parse YAML config
# --------------------------
def parse_args_and_config():
    with open(args.config, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)

    namespace_config = dict2namespace(dict_config)
    namespace_config.args = args

    # Override model/optimizer resume paths if passed
    if args.resume_model is not None:
        namespace_config.model.model_load_path = args.resume_model
    if args.resume_optim is not None:
        namespace_config.model.optim_sche_load_path = args.resume_optim

    # Override max epoch/steps if passed manually
    if args.max_epoch is not None:
        namespace_config.training.n_epochs = args.max_epoch
    if args.max_steps is not None:
        namespace_config.training.n_steps = args.max_steps

    # ===== SB CHANGE START =====
    # Enable SB-finetune behavior
    if args.sb_finetune:
        print("SB-FINETUNE MODE: Enabled")
        if not hasattr(namespace_config, "BB"):
            raise ValueError("Config missing BB section required for SB finetuning")

        if not hasattr(namespace_config.model.BB, "params"):
            raise ValueError("Config missing model.BB.params section required for SB finetuning")

        # Mark SB-finetune in config
        namespace_config.model.BB.params.use_sb_finetune = True

        # SB finetune should ALWAYS restart epochs & steps unless user explicitly overrides
        print("SB-FINETUNE: Resetting training counters to start from epoch 0 & step 0")

        namespace_config.training.reset_training_counters = True
    else:
        namespace_config.model.BB.params.use_sb_finetune = False
        namespace_config.training.reset_training_counters = False
    # ===== SB CHANGE END =====

    return namespace_config, namespace2dict(namespace_config)


# --------------------------
# Step 6: DDP function
# --------------------------
def DDP_run_fn(rank, world_size, config):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    config.training.device = [device]
    config.training.local_rank = rank

    if hasattr(config.training, 'global_batch_size'):
        config.training.batch_size = max(1, config.training.global_batch_size // world_size)

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=world_size,
        rank=rank
    )
    set_random_seed(config.args.seed)

    print(f"[Rank {rank}] Using device: {torch.cuda.get_device_name(device)}, batch size: {config.training.batch_size}")

    runner = get_runner(config.runner, config)
    if config.args.train:
        runner.train()
    else:
        with torch.no_grad():
            runner.test()

    dist.destroy_process_group()


# --------------------------
# Step 7: Single-GPU / CPU runner
# --------------------------
def CPU_singleGPU_launcher(config):
    set_random_seed(config.args.seed)
    device = torch.device("cuda:0" if config.args.gpu_ids != "-1" else "cpu")
    config.training.device = [device]
    runner = get_runner(config.runner, config)
    if config.args.train:
        runner.train()
    else:
        with torch.no_grad():
            runner.test()

# --------------------------
# Step 8: DDP launcher
# --------------------------
def DDP_launcher(world_size, run_fn, config):
    mp.spawn(run_fn,
             args=(world_size, copy.deepcopy(config)),
             nprocs=world_size,
             join=True)

# --------------------------
# Step 9: Main
# --------------------------
def main():
    import torch
    torch.cuda.empty_cache()

    nconfig, dconfig = parse_args_and_config()
    args = nconfig.args

    if 'SLURM_NODELIST' in os.environ:
        master_addr = os.popen("scontrol show hostnames $SLURM_NODELIST | head -n 1").read().strip()
    else:
        master_addr = 'localhost'

    os.environ['MASTER_ADDR'] = master_addr

    if args.port == "auto":
        import random
        port = str(random.randint(20000, 65000))
        print(f"Auto-selected MASTER_PORT={port}")
        os.environ["MASTER_PORT"] = port
    else:
        os.environ["MASTER_PORT"] = args.port

    print(f"MASTER_ADDR={master_addr}, MASTER_PORT={args.port}")

    if args.gpu_ids.lower() == "all":
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            print("No GPUs detected. Using CPU.")
            args.gpu_ids = "-1"
        else:
            args.gpu_ids = ",".join(str(i) for i in range(num_gpus))
            print(f"Using all GPUs: {args.gpu_ids}")

    if args.gpu_ids == "-1":
        print("Using CPU.")
        nconfig.training.use_DDP = False
        nconfig.training.device = [torch.device("cpu")]
        CPU_singleGPU_launcher(nconfig)
        return

    gpu_list = args.gpu_ids.split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids

    if len(gpu_list) > 1:
        print(f"Launching DDP on {len(gpu_list)} GPUs")
        nconfig.training.use_DDP = True
        DDP_launcher(world_size=len(gpu_list), run_fn=DDP_run_fn, config=nconfig)
    else:
        device = torch.device(f"cuda:{gpu_list[0]}")
        print(f"Using single GPU: {device}")
        nconfig.training.use_DDP = False
        nconfig.training.device = [device]
        CPU_singleGPU_launcher(nconfig)


if __name__ == "__main__":
    main()
