import os

import torch
import torch.optim.lr_scheduler
from torch.utils.data import DataLoader

from PIL import Image
from Register import Registers
from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from model.BrownianBridge.LatentBrownianBridgeModel import LatentBrownianBridgeModel
from runners.DiffusionBasedModelRunners.DiffusionBaseRunner import DiffusionBaseRunner
from runners.utils import weights_init, get_optimizer, get_dataset, make_dir, get_image_grid, save_single_image
from tqdm.autonotebook import tqdm


@Registers.runners.register_with_name('BBDMRunner')
class BBDMRunner(DiffusionBaseRunner):
    def __init__(self, config):
        super().__init__(config)

    # ------------------------------------------------------
    # MODEL INITIALIZATION
    # ------------------------------------------------------
    def initialize_model(self, config):
        if config.model.model_type == "BBDM":
            bbdmnet = BrownianBridgeModel(config.model).to(config.training.device[0])
        elif config.model.model_type == "LBBDM":
            bbdmnet = LatentBrownianBridgeModel(config.model).to(config.training.device[0])
        else:
            raise NotImplementedError

        bbdmnet.apply(weights_init)
        return bbdmnet

    # ------------------------------------------------------
    # LOADING CHECKPOINTS
    # ------------------------------------------------------
    def load_model_from_checkpoint(self):
        states = None

        if self.config.model.only_load_latent_mean_std:
            if self.config.model.__contains__('model_load_path') and self.config.model.model_load_path is not None:
                states = torch.load(self.config.model.model_load_path, map_location='cpu')
        else:
            states = super().load_model_from_checkpoint()

        # latent normalization state
        if self.config.model.normalize_latent:
            if states is not None:
                self.net.ori_latent_mean = states['ori_latent_mean'].to(self.config.training.device[0])
                self.net.ori_latent_std = states['ori_latent_std'].to(self.config.training.device[0])
                self.net.cond_latent_mean = states['cond_latent_mean'].to(self.config.training.device[0])
                self.net.cond_latent_std = states['cond_latent_std'].to(self.config.training.device[0])
            else:
                if self.config.args.train:
                    self.get_latent_mean_std()

    # ------------------------------------------------------
    # PRINT MODEL PARAMETER SUMMARY
    # ------------------------------------------------------
    def print_model_summary(self, net):
        def get_parameter_number(model):
            total_num = sum(p.numel() for p in model.parameters())
            trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
            return total_num, trainable_num

        total_num, trainable_num = get_parameter_number(net)
        print("Total Number of parameter: %.2fM" % (total_num / 1e6))
        print("Trainable Number of parameter: %.2fM" % (trainable_num / 1e6))

    # ------------------------------------------------------
    # OPTIMIZER
    # ------------------------------------------------------
    def initialize_optimizer_scheduler(self, net, config):
        optimizer = get_optimizer(config.model.BB.optimizer, net.get_parameters())
        print(f'optimizer = {str(config.model.BB.optimizer.optimizer)}')

        if config.model.BB.optimizer.optimizer == 'AdamW':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer,
                **vars(config.model.BB.lr_scheduler)
            )
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer=optimizer,
                mode='min',
                verbose=True,
                threshold_mode='rel',
                **vars(config.model.BB.lr_scheduler)
            )

        return [optimizer], [scheduler]

    # ------------------------------------------------------
    # SAVE CHECKPOINT (latent stats included)
    # ------------------------------------------------------
    @torch.no_grad()
    def get_checkpoint_states(self, stage='epoch_end'):
        model_states, optimizer_scheduler_states = super().get_checkpoint_states()

        if self.config.model.normalize_latent:
            if self.config.training.use_DDP:
                model_states['ori_latent_mean'] = self.net.module.ori_latent_mean
                model_states['ori_latent_std'] = self.net.module.ori_latent_std
                model_states['cond_latent_mean'] = self.net.module.cond_latent_mean
                model_states['cond_latent_std'] = self.net.module.cond_latent_std
            else:
                model_states['ori_latent_mean'] = self.net.ori_latent_mean
                model_states['ori_latent_std'] = self.net.ori_latent_std
                model_states['cond_latent_mean'] = self.net.cond_latent_mean
                model_states['cond_latent_std'] = self.net.cond_latent_std

        return model_states, optimizer_scheduler_states

    # ------------------------------------------------------
    # RESTORED FUNCTION — REQUIRED FOR LBBDM
    # ------------------------------------------------------
    @torch.no_grad()
    def get_latent_mean_std(self):
        train_dataset, val_dataset, test_dataset = get_dataset(self.config.data)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.data.train.batch_size,
            shuffle=True,
            num_workers=8,
            drop_last=True
        )

        total_ori_mean = None
        total_ori_var = None
        total_cond_mean = None
        total_cond_var = None

        def calc_mean(batch, total_ori_mean=None, total_cond_mean=None):
            (x, x_name), (x_cond, x_cond_name) = batch
            x = x.to(self.config.training.device[0])
            x_cond = x_cond.to(self.config.training.device[0])

            x_latent = self.net.encode(x, cond=False, normalize=False)
            x_cond_latent = self.net.encode(x_cond, cond=True, normalize=False)

            x_mean = x_latent.mean(axis=[0, 2, 3], keepdim=True)
            total_ori_mean = x_mean if total_ori_mean is None else x_mean + total_ori_mean

            x_cond_mean = x_cond_latent.mean(axis=[0, 2, 3], keepdim=True)
            total_cond_mean = x_cond_mean if total_cond_mean is None else x_cond_mean + total_cond_mean
            return total_ori_mean, total_cond_mean

        def calc_var(batch, ori_latent_mean=None, cond_latent_mean=None, total_ori_var=None, total_cond_var=None):
            (x, x_name), (x_cond, x_cond_name) = batch
            x = x.to(self.config.training.device[0])
            x_cond = x_cond.to(self.config.training.device[0])

            x_latent = self.net.encode(x, cond=False, normalize=False)
            x_cond_latent = self.net.encode(x_cond, cond=True, normalize=False)

            x_var = ((x_latent - ori_latent_mean) ** 2).mean(axis=[0, 2, 3], keepdim=True)
            total_ori_var = x_var if total_ori_var is None else x_var + total_ori_var

            x_cond_var = ((x_cond_latent - cond_latent_mean) ** 2).mean(axis=[0, 2, 3], keepdim=True)
            total_cond_var = x_cond_var if total_cond_var is None else x_cond_var + total_cond_var
            return total_ori_var, total_cond_var

        # mean
        print("start calculating latent mean")
        batch_count = 0
        for train_batch in tqdm(train_loader):
            batch_count += 1
            total_ori_mean, total_cond_mean = calc_mean(train_batch, total_ori_mean, total_cond_mean)

        ori_latent_mean = total_ori_mean / batch_count
        cond_latent_mean = total_cond_mean / batch_count

        self.net.ori_latent_mean = ori_latent_mean
        self.net.cond_latent_mean = cond_latent_mean

        # variance
        print("start calculating latent std")
        batch_count = 0
        for train_batch in tqdm(train_loader):
            batch_count += 1
            total_ori_var, total_cond_var = calc_var(
                train_batch,
                ori_latent_mean=ori_latent_mean,
                cond_latent_mean=cond_latent_mean,
                total_ori_var=total_ori_var,
                total_cond_var=total_cond_var,
            )

        ori_latent_var = total_ori_var / batch_count
        cond_latent_var = total_cond_var / batch_count

        self.net.ori_latent_std = torch.sqrt(ori_latent_var)
        self.net.cond_latent_std = torch.sqrt(cond_latent_var)

        print(self.net.ori_latent_mean)
        print(self.net.ori_latent_std)
        print(self.net.cond_latent_mean)
        print(self.net.cond_latent_std)

    # ------------------------------------------------------
    # LOSS FUNCTION
    # ------------------------------------------------------
    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):
        (x, x_name), (x_cond, x_cond_name) = batch
        x = x.to(self.config.training.device[0])
        x_cond = x_cond.to(self.config.training.device[0])
        

        # SB Changes Start 
        loss, info = net(x, x_cond)
       # SB Changes End
       
        if write:
            self.writer.add_scalar(f'loss/{stage}', loss, step)

            if 'cbddm_loss' in info:
                self.writer.add_scalar(f'cbddm_loss/{stage}', info['cbddm_loss'], step)
            
            # SB Changes Start
            if 'sb_vel_loss' in info:
                self.writer.add_scalar(f'sb_vel_loss/{stage}', info['sb_vel_loss'], step)
            # SB Changes End

        return loss

    # ------------------------------------------------------
    # SAMPLING FUNCTIONS
    # ------------------------------------------------------
    @torch.no_grad()
    def sample(self, net, batch, sample_path, stage='train'):
        sample_path = make_dir(os.path.join(sample_path, f'{stage}_sample'))

        (x, x_name), (x_cond, x_cond_name) = batch
        batch_size = min(x.shape[0], 4)

        x = x[:batch_size].to(self.config.training.device[0])
        x_cond = x_cond[:batch_size].to(self.config.training.device[0])

        grid_size = 4

        sample = net.sample(x_cond, clip_denoised=self.config.testing.clip_denoised).cpu()
        image_grid = get_image_grid(sample, grid_size, to_normal=self.config.data.dataset_config.to_normal)
        Image.fromarray(image_grid).save(os.path.join(sample_path, 'skip_sample.png'))

        if stage != 'test':
            self.writer.add_image(f'{stage}_skip_sample', image_grid, self.global_step, dataformats='HWC')

        x_cond_vis = x_cond.mean(dim=1) if x_cond.dim() == 5 else x_cond
        cond_grid = get_image_grid(x_cond_vis.cpu(), grid_size, to_normal=self.config.data.dataset_config.to_normal)
        Image.fromarray(cond_grid).save(os.path.join(sample_path, 'condition.png'))

        if stage != 'test':
            self.writer.add_image(f'{stage}_condition', cond_grid, self.global_step, dataformats='HWC')

        gt_grid = get_image_grid(x.cpu(), grid_size, to_normal=self.config.data.dataset_config.to_normal)
        Image.fromarray(gt_grid).save(os.path.join(sample_path, 'ground_truth.png'))

        if stage != 'test':
            self.writer.add_image(f'{stage}_ground_truth', gt_grid, self.global_step, dataformats='HWC')

    # ------------------------------------------------------
    # EVALUATION SAMPLING
    # ------------------------------------------------------
    @torch.no_grad()
    def sample_to_eval(self, net, test_loader, sample_path):
        condition_path = make_dir(os.path.join(sample_path, 'condition'))
        gt_path = make_dir(os.path.join(sample_path, 'ground_truth'))
        result_path = make_dir(os.path.join(sample_path, str(self.config.model.BB.params.sample_step)))

        pbar = tqdm(test_loader, total=len(test_loader))
        batch_size = self.config.data.test.batch_size
        to_normal = self.config.data.dataset_config.to_normal
        sample_num = self.config.testing.sample_num

        for test_batch in pbar:
            (x, x_name), (x_cond, x_cond_name) = test_batch
            x = x.to(self.config.training.device[0])
            x_cond = x_cond.to(self.config.training.device[0])

            for j in range(sample_num):
                sample = net.sample(x_cond, clip_denoised=False)

                for i in range(batch_size):
                    condition = x_cond[i].mean(dim=0) if x_cond[i].dim() == 4 else x_cond[i]
                    gt = x[i]
                    result = sample[i]

                    if j == 0:
                        save_single_image(condition, condition_path, f'{x_cond_name[i]}.png', to_normal=to_normal)
                        save_single_image(gt, gt_path, f'{x_name[i]}.png', to_normal=to_normal)

                    if sample_num > 1:
                        result_path_i = make_dir(os.path.join(result_path, x_name[i]))
                        save_single_image(result, result_path_i, f'output_{j}.png', to_normal=to_normal)
                    else:
                        save_single_image(result, result_path, f'{x_name[i]}.png', to_normal=to_normal)
