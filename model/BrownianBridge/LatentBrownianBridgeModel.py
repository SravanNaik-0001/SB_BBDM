import itertools
import pdb
import random
import torch
import torch.nn as nn
from tqdm.autonotebook import tqdm

from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
from model.VQGAN.vqgan import VQModel
# sayali
from model.fusion import MeanFusion, ChannelAttentionFusion, CrossAttentionFusion, MaxFusion


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


class LatentBrownianBridgeModel(BrownianBridgeModel):
    def __init__(self, model_config):
        super().__init__(model_config)

        # sayali -start
                # --- view fusion for multi-view SAR conditions ---
        # model_config should contain a `fusion` dict, e.g.:
        # model_config.fusion = {'type': 'channel_attention', 'hidden': 64}
        fusion_cfg = getattr(model_config, 'fusion', None) or {}
        ftype = getattr(fusion_cfg,'type', 'mean')
        in_ch = getattr(model_config, 'in_channels', None)
        # if not provided, infer channels later during forward/encode
        if ftype == 'mean':
            self.view_fusion = MeanFusion()
        elif ftype == 'max':
            self.view_fusion = MaxFusion()
        elif ftype == 'channel_attention':
            # if in_ch is None, we will lazy-init with first batch
            if in_ch is not None:
                self.view_fusion = ChannelAttentionFusion(in_ch, hidden=fusion_cfg.get('hidden', 64))
            else:
                self.view_fusion = None
                self._fusion_cfg = fusion_cfg
        elif ftype == 'cross_attention':
            if in_ch is not None:
                self.view_fusion = CrossAttentionFusion(in_ch,
                                                        embed_dim=fusion_cfg.get('embed_dim', 256),
                                                        n_heads=fusion_cfg.get('n_heads', 4))
            else:
                self.view_fusion = None
                self._fusion_cfg = fusion_cfg
        else:
            raise NotImplementedError(f'Unknown fusion type {ftype}')
        # sayali -end

        self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
        self.vqgan.train = disabled_train
        for param in self.vqgan.parameters():
            param.requires_grad = False
        print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

        # Condition Stage Model
        if self.condition_key == 'nocond':
            self.cond_stage_model = None
        elif self.condition_key == 'first_stage':
            self.cond_stage_model = self.vqgan
        elif self.condition_key == 'SpatialRescaler':
            self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
        else:
            raise NotImplementedError

    def get_ema_net(self):
        return self

    def get_parameters(self):
        if self.condition_key == 'SpatialRescaler':
            print("get parameters to optimize: SpatialRescaler, UNet")
            params = itertools.chain(self.denoise_fn.parameters(), self.cond_stage_model.parameters())
        else:
            print("get parameters to optimize: UNet")
            params = self.denoise_fn.parameters()
        return params

    def apply(self, weights_init):
        super().apply(weights_init)
        if self.cond_stage_model is not None:
            self.cond_stage_model.apply(weights_init)
        return self

    def forward(self, x, x_cond, context=None):
        with torch.no_grad():
            x_latent = self.encode(x, cond=False)
            x_cond_latent = self.encode(x_cond, cond=True)
        context = self.get_cond_stage_context(x_cond)
        return super().forward(x_latent.detach(), x_cond_latent.detach(), context)
    # sayali - commented to make it multi view
    # def get_cond_stage_context(self, x_cond):
    #     if self.cond_stage_model is not None:
    #         context = self.cond_stage_model(x_cond)
    #         if self.condition_key == 'first_stage':
    #             context = context.detach()
    #     else:
    #         context = None
    #     return context
    def get_cond_stage_context(self, x_cond):
        """
        If cond_stage_model is present, fuse multi-view x_cond first (if necessary)
        and then pass the fused (B,C,H,W) tensor to cond_stage_model (VQGAN / SpatialRescaler).
        """
        # If x_cond is multi-view (B, V, C, H, W), fuse into (B, C, H, W)
        if x_cond is not None and x_cond.dim() == 5:
            # lazy init of fusion module if needed
            if getattr(self, 'view_fusion', None) is None:
                # infer channels from incoming x_cond
                V = x_cond.shape[1]
                C = x_cond.shape[2]
                ftype = self._fusion_cfg.get('type', 'channel_attention')
                if ftype == 'mean':
                    self.view_fusion = MeanFusion()
                elif ftype == 'max':
                    self.view_fusion = MaxFusion()
                elif ftype == 'channel_attention':
                    self.view_fusion = ChannelAttentionFusion(C, hidden=self._fusion_cfg.get('hidden', 64))
                elif ftype == 'cross_attention':
                    self.view_fusion = CrossAttentionFusion(C,
                                                            embed_dim=self._fusion_cfg.get('embed_dim', 256),
                                                            n_heads=self._fusion_cfg.get('n_heads', 4))
                else:
                    raise NotImplementedError
            x_cond_fused = self.view_fusion(x_cond)
        else:
            # assume already (B,C,H,W) or None
            x_cond_fused = x_cond

        if self.cond_stage_model is not None and x_cond_fused is not None:
            context = self.cond_stage_model(x_cond_fused)
            if self.condition_key == 'first_stage':
                context = context.detach()
        else:
            context = None
        return context
# sayali - edited to make it multi view
    # @torch.no_grad()
    # def encode(self, x, cond=True, normalize=None):
    #     normalize = self.model_config.normalize_latent if normalize is None else normalize
    #     model = self.vqgan
    #     x_latent = model.encoder(x)
    #     if not self.model_config.latent_before_quant_conv:
    #         x_latent = model.quant_conv(x_latent)
    #     if normalize:
    #         if cond:
    #             x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
    #         else:
    #             x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
    #     return x_latent

    @torch.no_grad()
    def encode(self, x, cond=True, normalize=None):
        """
        encode accepts:
          - x (B, C, H, W) -> normal
          - x_cond (B, V, C, H, W) when cond=True -> will be fused to (B, C, H, W) first
        """
        normalize = self.model_config.normalize_latent if normalize is None else normalize

        # If multi-view conditional input, fuse it first
        if cond and x is not None and x.dim() == 5:
            # lazy init for fusion if needed (same logic as get_cond_stage_context)
            if getattr(self, 'view_fusion', None) is None:
                C = x.shape[2]
                fusion_cfg = getattr(self, '_fusion_cfg', getattr(self.model_config, 'fusion', {}) or {})
                ftype = getattr(fusion_cfg,'type', 'channel_attention')
                if ftype == 'mean':
                    self.view_fusion = MeanFusion()
                elif ftype == 'max':
                    self.view_fusion = MaxFusion()
                elif ftype == 'channel_attention':
                    self.view_fusion = ChannelAttentionFusion(C, hidden=getattr(fusion_cfg,'hidden', 64))
                elif ftype == 'cross_attention':
                    self.view_fusion = CrossAttentionFusion(C,
                                                            embed_dim=getattr(fusion_cfg,'embed_dim', 256),
                                                            n_heads=getattr(fusion_cfg,'n_heads', 4))
                else:

                    raise NotImplementedError
            if self.view_fusion is not None:
                # ensure fusion module is on same device as input x (handles DDP/wrapping order)
                try:
                    target_device = x.device
                    # move module only if devices differ (cheap check)
                    param_device = next(self.view_fusion.parameters()).device
                    if param_device != target_device:
                        self.view_fusion.to(target_device)
                except StopIteration:
                    # no parameters in fusion (unlikely) — still attempt to move module
                    self.view_fusion.to(x.device)


            # fused -> (B, C, H, W)
            x = self.view_fusion(x)

        # Now x is (B,C,H,W) for encoder
        model = self.vqgan
        x_latent = model.encoder(x)
        if not self.model_config.latent_before_quant_conv:
            x_latent = model.quant_conv(x_latent)
        if normalize:
            if cond:
                x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
            else:
                x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
        return x_latent


    @torch.no_grad()
    def decode(self, x_latent, cond=True, normalize=None):
        normalize = self.model_config.normalize_latent if normalize is None else normalize
        if normalize:
            if cond:
                x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
            else:
                x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
        model = self.vqgan
        if self.model_config.latent_before_quant_conv:
            x_latent = model.quant_conv(x_latent)
        x_latent_quant, loss, _ = model.quantize(x_latent)
        out = model.decode(x_latent_quant)
        return out

    @torch.no_grad()
    def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
        x_cond_latent = self.encode(x_cond, cond=True)
        if sample_mid_step:
            temp, one_step_temp = self.p_sample_loop(y=x_cond_latent,
                                                     context=self.get_cond_stage_context(x_cond),
                                                     clip_denoised=clip_denoised,
                                                     sample_mid_step=sample_mid_step)
            out_samples = []
            for i in tqdm(range(len(temp)), initial=0, desc="save output sample mid steps", dynamic_ncols=True,
                          smoothing=0.01):
                with torch.no_grad():
                    out = self.decode(temp[i].detach(), cond=False)
                out_samples.append(out.to('cpu'))

            one_step_samples = []
            for i in tqdm(range(len(one_step_temp)), initial=0, desc="save one step sample mid steps",
                          dynamic_ncols=True,
                          smoothing=0.01):
                with torch.no_grad():
                    out = self.decode(one_step_temp[i].detach(), cond=False)
                one_step_samples.append(out.to('cpu'))
            return out_samples, one_step_samples
        else:
            temp = self.p_sample_loop(y=x_cond_latent,
                                      context=self.get_cond_stage_context(x_cond),
                                      clip_denoised=clip_denoised,
                                      sample_mid_step=sample_mid_step)
            x_latent = temp
            out = self.decode(x_latent, cond=False)
            return out

    @torch.no_grad()
    def sample_vqgan(self, x):
        x_rec, _ = self.vqgan(x)
        return x_rec

    # @torch.no_grad()
    # def reverse_sample(self, x, skip=False):
    #     x_ori_latent = self.vqgan.encoder(x)
    #     temp, _ = self.brownianbridge.reverse_p_sample_loop(x_ori_latent, x, skip=skip, clip_denoised=False)
    #     x_latent = temp[-1]
    #     x_latent = self.vqgan.quant_conv(x_latent)
    #     x_latent_quant, _, _ = self.vqgan.quantize(x_latent)
    #     out = self.vqgan.decode(x_latent_quant)
    #     return out
