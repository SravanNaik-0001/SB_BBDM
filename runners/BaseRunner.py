import argparse
import datetime
import pdb
import time

import yaml
import os
import traceback

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP

from abc import ABC, abstractmethod
from tqdm.autonotebook import tqdm

from evaluation.FID import calc_FID
from evaluation.LPIPS import calc_LPIPS
from runners.base.EMA import EMA
from runners.utils import make_save_dirs, make_dir, get_dataset, remove_file


class BaseRunner(ABC):
    def __init__(self, config):
        self.net = None
        self.optimizer = None
        self.scheduler = None
        self.config = config

        # training counters
        self.global_epoch = 0
        if config.args.sample_at_start:
            self.global_step = -1
        else:
            self.global_step = 0

        self.use_ema = getattr(config, "use_ema", False)

        # checkpoint & logging paths
        self.GAN_buffer = {}
        self.topk_checkpoints = {}

        self.config.result = argparse.Namespace()
        self.config.result.image_path, \
        self.config.result.ckpt_path, \
        self.config.result.log_path, \
        self.config.result.sample_path, \
        self.config.result.sample_to_eval_path = make_save_dirs(
            self.config.args,
            prefix=self.config.data.dataset_name,
            suffix=self.config.model.model_name
        )

        self.save_config()
        self.writer = SummaryWriter(self.config.result.log_path)

        # initialize model + optimizer + scheduler
        self.net, self.optimizer, self.scheduler = self.initialize_model_optimizer_scheduler(self.config)
        self.print_model_summary(self.net)

        # ===== load checkpoint BEFORE DDP =====
        model_states = self.load_model_from_checkpoint()

        # DDP wrapper
        if self.config.training.use_DDP:
            self.net = DDP(
                self.net,
                device_ids=[self.config.training.local_rank],
                output_device=self.config.training.local_rank,
                find_unused_parameters=True     # <-- THE FIX
                )
            
        else:
            self.net = self.net.to(self.config.training.device[0])

        # EMA initialization
        self.use_ema = False if not self.config.model.__contains__('EMA') else self.config.model.EMA.use_ema
        if self.use_ema:
            self.ema = EMA(self.config.model.EMA.ema_decay)
            self.update_ema_interval = self.config.model.EMA.update_ema_interval
            self.start_ema_step = self.config.model.EMA.start_ema_step

            if model_states is not None and 'ema' in model_states:
                self.ema.shadow = model_states['ema']
                if self.config.training.use_DDP:
                    self.ema.reset_device(self.net.module)
                else:
                    self.ema.reset_device(self.net)
            else:
                if self.config.training.use_DDP:
                    self.ema.register(self.net.module)
                else:
                    self.ema.register(self.net)

    # ---------------------------
    # Save configuration file
    # ---------------------------
    def save_config(self):
        save_path = os.path.join(self.config.result.ckpt_path, 'config.yaml')
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f)

    # ---------------------------
    # Initialize model/optim/scheduler
    # ---------------------------
    def initialize_model_optimizer_scheduler(self, config, is_test=False):
        net = self.initialize_model(config)
        optimizer, scheduler = None, None
        if not is_test:
            optimizer, scheduler = self.initialize_optimizer_scheduler(net, config)
        return net, optimizer, scheduler

    # ---------------------------
    # Load checkpoint + SB-finetune logic
    # ---------------------------
    def load_model_from_checkpoint(self):
        model_states = None

        if self.config.model.__contains__('model_load_path') and self.config.model.model_load_path is not None:
            print(f"load model {self.config.model.model_name} from {self.config.model.model_load_path}")
            model_states = torch.load(self.config.model.model_load_path, map_location='cpu')

            # ===== SB CHANGE START =====
            use_sb_finetune = getattr(self.config.model.BB.params, "use_sb_finetune", False)

            if use_sb_finetune:
                print("SB-Finetune active: resetting global_step and global_epoch to 0.")
                self.global_epoch = 0
                self.global_step = 0
            else:
                self.global_epoch = model_states['epoch']
                self.global_step = model_states['step']
            # ===== SB CHANGE END =====

            # Load weights
            self.net.load_state_dict(model_states['model'], strict=False)

            # load EMA if available
            if self.use_ema and 'ema' in model_states:
                self.ema.shadow = model_states['ema']
                self.ema.reset_device(self.net)

            # load optimizer + scheduler
            if self.config.args.train:
                if self.config.model.__contains__('optim_sche_load_path') and \
                        self.config.model.optim_sche_load_path is not None:
                    optimizer_scheduler_states = torch.load(
                        self.config.model.optim_sche_load_path, map_location='cpu'
                    )
                    for i in range(len(self.optimizer)):
                        self.optimizer[i].load_state_dict(optimizer_scheduler_states['optimizer'][i])

                    if self.scheduler is not None:
                        for i in range(len(self.optimizer)):
                            self.scheduler[i].load_state_dict(optimizer_scheduler_states['scheduler'][i])

        return model_states

    # ---------------------------
    # Save checkpoint + SB metadata
    # ---------------------------
    def get_checkpoint_states(self, stage='epoch_end'):
        optimizer_state = [opt.state_dict() for opt in self.optimizer]
        scheduler_state = [sch.state_dict() for sch in self.scheduler] if self.scheduler else []

        optimizer_scheduler_states = {
            'optimizer': optimizer_state,
            'scheduler': scheduler_state
        }

        model_states = {
            'step': self.global_step,
        }

        if self.config.training.use_DDP:
            model_states['model'] = self.net.module.state_dict()
        else:
            model_states['model'] = self.net.state_dict()

        if stage == 'exception':
            model_states['epoch'] = self.global_epoch
        else:
            model_states['epoch'] = self.global_epoch + 1

        if self.use_ema:
            model_states['ema'] = self.ema.shadow

        # ===== SB CHANGE START =====
        model_states['use_sb_finetune'] = getattr(self.config.model.BB.params, "use_sb_finetune", False)
        model_states['lambda_sb_vel'] = getattr(self.config.model.BB.params, "lambda_sb_vel", 0.0)
        # ===== SB CHANGE END =====

        return model_states, optimizer_scheduler_states

    # ---------------------------
    # EMA utilities
    # ---------------------------
    def step_ema(self):
        with_decay = False if self.global_step < self.start_ema_step else True
        if self.config.training.use_DDP:
            self.ema.update(self.net.module, with_decay=with_decay)
        else:
            self.ema.update(self.net, with_decay=with_decay)

    def apply_ema(self):
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.apply_shadow(self.net.module)
            else:
                self.ema.apply_shadow(self.net)

    def restore_ema(self):
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.restore(self.net.module)
            else:
                self.ema.restore(self.net)

    # ---------------------------
    # Validation
    # ---------------------------
    @torch.no_grad()
    def validation_step(self, val_batch, epoch, step):
        self.apply_ema()
        self.net.eval()
        loss = self.loss_fn(self.net, val_batch, epoch, step, opt_idx=0, stage='val_step')
        if len(self.optimizer) > 1:
            loss = self.loss_fn(self.net, val_batch, epoch, step, opt_idx=1, stage='val_step')
        self.restore_ema()

    @torch.no_grad()
    def validation_epoch(self, val_loader, epoch):
        self.apply_ema()
        self.net.eval()

        pbar = tqdm(val_loader, total=len(val_loader), smoothing=0.01)
        step = 0
        total_loss = 0
        dloss_sum = 0

        for val_batch in pbar:
            loss = self.loss_fn(self.net, val_batch, epoch, step, opt_idx=0, stage='val', write=False)
            total_loss += loss

            if len(self.optimizer) > 1:
                loss2 = self.loss_fn(self.net, val_batch, epoch, step, opt_idx=1, stage='val', write=False)
                dloss_sum += loss2

            step += 1

        avg_loss = total_loss / step
        self.writer.add_scalar(f'val_epoch/loss', avg_loss, epoch)

        if len(self.optimizer) > 1:
            avg_dloss = dloss_sum / step
            self.writer.add_scalar(f'val_dloss_epoch/loss', avg_dloss, epoch)

        self.restore_ema()
        return avg_loss

    # ---------------------------
    # Sampling convenience
    # ---------------------------
    @torch.no_grad()
    def sample_step(self, train_batch, val_batch):
        self.apply_ema()
        self.net.eval()

        sample_path = make_dir(os.path.join(self.config.result.image_path, str(self.global_step)))

        if self.config.training.use_DDP:
            self.sample(self.net.module, train_batch, sample_path, stage='train')
            self.sample(self.net.module, val_batch, sample_path, stage='val')
        else:
            self.sample(self.net, train_batch, sample_path, stage='train')
            self.sample(self.net, val_batch, sample_path, stage='val')

        self.restore_ema()

    # ---------------------------
    # ABSTRACT METHODS (unchanged)
    # ---------------------------
    @abstractmethod
    def print_model_summary(self, net): pass

    @abstractmethod
    def initialize_model(self, config): pass

    @abstractmethod
    def initialize_optimizer_scheduler(self, net, config): pass

    @abstractmethod
    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True): pass

    @abstractmethod
    def sample(self, net, batch, sample_path, stage='train'): pass

    @abstractmethod
    def sample_to_eval(self, net, test_loader, sample_path): pass
    
    #------------
    # the save_checkpint_correction
    #------------
    def on_save_checkpoint(self, net, train_loader, val_loader, epoch, step):
        """
        additional operations whilst saving checkpoint
        :param net: nn.Module
        :param train_loader: train data loader
        :param val_loader: val data loader
        :param epoch: epoch
        :param step: step
        :return:
        """
        pass

    # ---------------------------
    # Training loop (unchanged)
    # ---------------------------
    def train(self):
        print(self.__class__.__name__)

        train_dataset, val_dataset, test_dataset = get_dataset(self.config.data)
        train_sampler, val_sampler, test_sampler = None, None, None

        if self.config.training.use_DDP:
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()
            per_gpu_batch = max(1, self.config.training.global_batch_size // world_size)

            train_sampler = torch.utils.data.distributed.DistributedSampler(
                train_dataset, num_replicas=world_size, rank=rank, shuffle=True
            )
            val_sampler = torch.utils.data.distributed.DistributedSampler(
                val_dataset, num_replicas=world_size, rank=rank, shuffle=False
            )
            test_sampler = torch.utils.data.distributed.DistributedSampler(
                test_dataset, num_replicas=world_size, rank=rank, shuffle=False
            )

            train_loader = DataLoader(train_dataset, batch_size=per_gpu_batch,
                                      num_workers=0, drop_last=True, sampler=train_sampler)
            val_loader = DataLoader(val_dataset, batch_size=per_gpu_batch,
                                    num_workers=0, drop_last=True, sampler=val_sampler)
            test_loader = DataLoader(test_dataset, batch_size=per_gpu_batch,
                                     num_workers=0, drop_last=True, sampler=test_sampler)

        else:
            train_loader = DataLoader(train_dataset,
                                      batch_size=self.config.data.train.batch_size,
                                      shuffle=self.config.data.train.shuffle,
                                      num_workers=0, drop_last=True)
            val_loader = DataLoader(val_dataset,
                                    batch_size=self.config.data.val.batch_size,
                                    shuffle=self.config.data.val.shuffle,
                                    num_workers=0, drop_last=True)
            test_loader = DataLoader(test_dataset,
                                     batch_size=self.config.data.test.batch_size,
                                     shuffle=False, num_workers=0, drop_last=True)

        epoch_length = len(train_loader)
        start_epoch = self.global_epoch
        print(f"start training {self.config.model.model_name} on {self.config.data.dataset_name}, {epoch_length} iters per epoch")

        try:
            accumulate_grad_batches = self.config.training.accumulate_grad_batches

            for epoch in range(start_epoch, self.config.training.n_epochs):
                if self.global_step > self.config.training.n_steps:
                    break

                if self.config.training.use_DDP:
                    train_sampler.set_epoch(epoch)
                    val_sampler.set_epoch(epoch)

                pbar = tqdm(train_loader, total=len(train_loader), smoothing=0.01)
                self.global_epoch = epoch
                start_time = time.time()

                for train_batch in pbar:
                    self.global_step += 1
                    self.net.train()

                    losses = []
                    for i in range(len(self.optimizer)):
                        loss = self.loss_fn(
                            net=self.net,
                            batch=train_batch,
                            epoch=epoch,
                            step=self.global_step,
                            opt_idx=i,
                            stage='train'
                        )

                        loss.backward()

                        if self.global_step % accumulate_grad_batches == 0:
                            self.optimizer[i].step()
                            self.optimizer[i].zero_grad()
                            if self.scheduler:
                                self.scheduler[i].step(loss)

                        losses.append(loss.detach().mean())

                    if self.use_ema and self.global_step % (self.update_ema_interval * accumulate_grad_batches) == 0:
                        self.step_ema()

                    if len(self.optimizer) > 1:
                        pbar.set_description(
                            f'Epoch: [{epoch + 1}/{self.config.training.n_epochs}] '
                            f'iter: {self.global_step} loss-1: {losses[0]:.4f} loss-2: {losses[1]:.4f}'
                        )
                    else:
                        pbar.set_description(
                            f'Epoch: [{epoch + 1}/{self.config.training.n_epochs}] '
                            f'iter: {self.global_step} loss: {losses[0]:.4f}'
                        )

                    # validation & sampling
                    with torch.no_grad():
                        if self.global_step % 50 == 0:
                            val_batch = next(iter(val_loader))
                            self.validation_step(val_batch, epoch, self.global_step)

                        if self.global_step % int(self.config.training.sample_interval * epoch_length) == 0:
                            if not self.config.training.use_DDP or \
                               (self.config.training.use_DDP and self.config.training.local_rank == 0):
                                val_batch = next(iter(val_loader))
                                self.sample_step(train_batch, val_batch)

                elapsed = int(round(time.time() - start_time))
                print("training time:", str(datetime.timedelta(seconds=elapsed)))

                # validation
                if (epoch + 1) % self.config.training.validation_interval == 0 or \
                        (epoch + 1) == self.config.training.n_epochs:

                    if not self.config.training.use_DDP or \
                       (self.config.training.use_DDP and self.config.training.local_rank == 0):

                        with torch.no_grad():
                            print("validating epoch...")
                            avg_loss = self.validation_epoch(val_loader, epoch)
                            print("validating epoch success")

                # checkpoint save
                if (epoch + 1) % self.config.training.save_interval == 0 or \
                        (epoch + 1) == self.config.training.n_epochs or \
                        self.global_step > self.config.training.n_steps:

                    if not self.config.training.use_DDP or \
                       (self.config.training.use_DDP and self.config.training.local_rank == 0):

                        with torch.no_grad():
                            print("saving latest checkpoint...")
                            self.on_save_checkpoint(self.net, train_loader, val_loader, epoch, self.global_step)
                            model_states, optimizer_scheduler_states = self.get_checkpoint_states(stage='epoch_end')

                            # overwrite last checkpoint
                            torch.save(model_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'latest_model_{epoch + 1}.pth'))
                            torch.save(optimizer_scheduler_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'latest_optim_sche_{epoch + 1}.pth'))

                            torch.save(model_states,
                                       os.path.join(self.config.result.ckpt_path, 'last_model.pth'))
                            torch.save(optimizer_scheduler_states,
                                       os.path.join(self.config.result.ckpt_path, 'last_optim_sche.pth'))

        except BaseException:
            if not self.config.training.use_DDP or \
               (self.config.training.use_DDP and self.config.training.local_rank == 0):

                print("exception save model start....")
                model_states, optimizer_scheduler_states = self.get_checkpoint_states(stage='exception')

                torch.save(model_states,
                           os.path.join(self.config.result.ckpt_path, 'last_model.pth'))
                torch.save(optimizer_scheduler_states,
                           os.path.join(self.config.result.ckpt_path, 'last_optim_sche.pth'))

                print("exception save model success!")

            traceback.print_exc()


    # ---------------------------
    # TEST LOOP
    # ---------------------------
    @torch.no_grad()
    def test(self):
        train_dataset, val_dataset, test_dataset = get_dataset(self.config.data)
        if test_dataset is None:
            test_dataset = val_dataset

        if self.config.training.use_DDP:
            test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset)
            test_loader = DataLoader(test_dataset,
                                     batch_size=self.config.data.test.batch_size,
                                     shuffle=False,
                                     num_workers=1,
                                     drop_last=True,
                                     sampler=test_sampler)
        else:
            test_loader = DataLoader(test_dataset,
                                     batch_size=self.config.data.test.batch_size,
                                     shuffle=False,
                                     num_workers=1,
                                     drop_last=True)

        if self.use_ema:
            self.apply_ema()

        self.net.eval()

        if self.config.args.sample_to_eval:
            sample_path = self.config.result.sample_to_eval_path

            if self.config.training.use_DDP:
                self.sample_to_eval(self.net.module, test_loader, sample_path)
            else:
                self.sample_to_eval(self.net, test_loader, sample_path)

        else:
            test_iter = iter(test_loader)
            for i in tqdm(range(1)):
                test_batch = next(test_iter)
                sample_path = os.path.join(self.config.result.sample_path, str(i))

                if self.config.training.use_DDP:
                    self.sample(self.net.module, test_batch, sample_path, stage='test')
                else:
                    self.sample(self.net, test_batch, sample_path, stage='test')
