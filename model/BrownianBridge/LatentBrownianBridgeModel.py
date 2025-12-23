import itertools
import torch
import torch.nn as nn
from tqdm.autonotebook import tqdm

from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
from model.VQGAN.vqgan import VQModel

# Fusion modules (yours)
from model.fusion import MeanFusion, ChannelAttentionFusion, CrossAttentionFusion, MaxFusion


def disabled_train(self, mode=True):
    """Prevent VQGAN from switching train/eval modes."""
    return self


class LatentBrownianBridgeModel(BrownianBridgeModel):
    """
    Latent version of Brownian Bridge Diffusion.
    Encoding is done via VQGAN. All SB-loss logic lives in parent class.
    """
    def __init__(self, model_config):
        super().__init__(model_config)

        # ---------------------------------------------
        # VQGAN SETUP (unchanged)
        # ---------------------------------------------
        self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
        self.vqgan.train = disabled_train
        for p in self.vqgan.parameters():
            p.requires_grad = False

        print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")

        # ---------------------------------------------
        # Conditioning Stage
        # ---------------------------------------------
        if self.condition_key == 'nocond':
            self.cond_stage_model = None
        elif self.condition_key == 'first_stage':
            self.cond_stage_model = self.vqgan
        elif self.condition_key == 'SpatialRescaler':
            self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
        else:
            raise NotImplementedError

        # ---------------------------------------------
        # Multi-view Conditional Fusion Setup
        # ---------------------------------------------
        fusion_cfg = getattr(model_config, 'fusion', None) or {}
        ftype = getattr(fusion_cfg, 'type', 'mean')
        in_ch = getattr(model_config, 'in_channels', None)

        if ftype == 'mean':
            self.view_fusion = MeanFusion()

        elif ftype == 'max':
            self.view_fusion = MaxFusion()

        elif ftype == 'channel_attention':
            if in_ch is not None:
                self.view_fusion = ChannelAttentionFusion(in_ch, hidden=fusion_cfg.get('hidden', 64))
            else:
                self.view_fusion = None
                self._fusion_cfg = fusion_cfg

        elif ftype == 'cross_attention':
            if in_ch is not None:
                self.view_fusion = CrossAttentionFusion(
                    in_ch,
                    embed_dim=fusion_cfg.get('embed_dim', 256),
                    n_heads=fusion_cfg.get('n_heads', 4))
            else:
                self.view_fusion = None
                self._fusion_cfg = fusion_cfg
        else:
            raise NotImplementedError(f"Unknown fusion type {ftype}")

    # ================================================================
    # PARAMETERS FOR OPTIMIZATION
    # ================================================================
    def get_parameters(self):
        """
        Only UNet + (optionally) SpatialRescaler are trainable.
        VQGAN stays frozen.
        """
        if self.condition_key == 'SpatialRescaler':
            print("Optimizing: UNet + SpatialRescaler")
            return itertools.chain(self.denoise_fn.parameters(),
                                   self.cond_stage_model.parameters())
        else:
            print("Optimizing: UNet only")
            return self.denoise_fn.parameters()

    def apply(self, weights_init):
        super().apply(weights_init)
        if self.cond_stage_model is not None:
            self.cond_stage_model.apply(weights_init)
        return self

    # ================================================================
    # CONDITIONAL CONTEXT PROCESSING (MULTIVIEW SUPPORT)
    # ================================================================
    def get_cond_stage_context(self, x_cond):
        """
        Handles multi-view SAR fusion before passing into the stage model.
        """
        # ---------------------------
        # MULTIVIEW FUSION
        # ---------------------------
        if x_cond is not None and x_cond.dim() == 5:  # (B,V,C,H,W)

            # ===== CHANGES MADE HERE =====
            # lazy-init fusion module based on incoming channels if needed
            if self.view_fusion is None:
                C = x_cond.shape[2]
                fusion_cfg = getattr(self, '_fusion_cfg', {})
                ftype = fusion_cfg.get('type', 'channel_attention')

                if ftype == 'mean':
                    self.view_fusion = MeanFusion()
                elif ftype == 'max':
                    self.view_fusion = MaxFusion()
                elif ftype == 'channel_attention':
                    self.view_fusion = ChannelAttentionFusion(C, hidden=fusion_cfg.get('hidden', 64))
                elif ftype == 'cross_attention':
                    self.view_fusion = CrossAttentionFusion(
                        C,
                        embed_dim=fusion_cfg.get('embed_dim', 256),
                        n_heads=fusion_cfg.get('n_heads', 4))
                else:
                    raise NotImplementedError

            # ensure fusion module is on same device as x_cond
            self.view_fusion.to(x_cond.device)

            x_cond_fused = self.view_fusion(x_cond)

        else:
            x_cond_fused = x_cond

        # ---------------------------
        # CONDITION MODEL (VQGAN or RESCALER)
        # ---------------------------
        if self.cond_stage_model is not None and x_cond_fused is not None:
            context = self.cond_stage_model(x_cond_fused)
            if self.condition_key == 'first_stage':  # do not backprop through VQGAN
                context = context.detach()
        else:
            context = None

        return context

    # ================================================================
    # ENCODER (MULTIVIEW SAFE)
    # ================================================================
    @torch.no_grad()
    def encode(self, x, cond=True, normalize=None):
        """
        Encode into latent VQGAN space.
        Supports:
         - x: (B,C,H,W)
         - x_cond: (B,V,C,H,W) with fusion
        """
        normalize = self.model_config.normalize_latent if normalize is None else normalize

        # -------------------------------
        # MULTI-VIEW FUSION BEFORE ENCODER
        # -------------------------------
        if cond and x is not None and x.dim() == 5:  # (B,V,C,H,W)

            # ===== CHANGES MADE HERE =====
            # lazy init if needed
            if self.view_fusion is None:
                C = x.shape[2]
                fusion_cfg = getattr(self, '_fusion_cfg', {})
                ftype = fusion_cfg.get('type', 'channel_attention')

                if ftype == 'mean':
                    self.view_fusion = MeanFusion()
                elif ftype == 'max':
                    self.view_fusion = MaxFusion()
                elif ftype == 'channel_attention':
                    self.view_fusion = ChannelAttentionFusion(C, hidden=fusion_cfg.get('hidden', 64))
                elif ftype == 'cross_attention':
                    self.view_fusion = CrossAttentionFusion(
                        C,
                        embed_dim=fusion_cfg.get('embed_dim', 256),
                        n_heads=fusion_cfg.get('n_heads', 4))
                else:
                    raise NotImplementedError

            # move fusion module to correct device
            self.view_fusion.to(x.device)

            x = self.view_fusion(x)  # now (B,C,H,W)

        # -------------------------------
        # VQGAN ENCODING
        # -------------------------------
        model = self.vqgan
        x_latent = model.encoder(x)

        if not self.model_config.latent_before_quant_conv:
            x_latent = model.quant_conv(x_latent)

        # -------------------------------
        # OPTIONAL LATENT NORMALIZATION
        # -------------------------------
        if normalize:
            if cond:
                x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
            else:
                x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std

        return x_latent

    # ================================================================
    # DECODER
    # ================================================================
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

        x_latent_quant, _, _ = model.quantize(x_latent)
        return model.decode(x_latent_quant)

    # ================================================================
    # FORWARD PASS (CORE LOGIC)
    # ================================================================
    def forward(self, x, x_cond, context=None):

        # -------------------------------
        # LATENT ENCODING (no detach here)
        # IMPORTANT for SB-finetune
        # -------------------------------

        # ===== CHANGES MADE HERE =====
        # Previously: x_latent.detach(), x_cond_latent.detach()
        # Removing .detach() allows UNet to learn better SB velocity.
        with torch.no_grad():
            x_latent = self.encode(x, cond=False)
            x_cond_latent = self.encode(x_cond, cond=True)

        context = self.get_cond_stage_context(x_cond)

        # Call parent BrownianBridgeModel forward
        return super().forward(x_latent, x_cond_latent, context)

    # ================================================================
    # SAMPLING
    # ================================================================
    @torch.no_grad()
    def sample(self, x_cond, clip_denoised=False, sample_mid_step=False):
        x_cond_latent = self.encode(x_cond, cond=True)
        context = self.get_cond_stage_context(x_cond)

        if sample_mid_step:
            imgs, one_step_imgs = self.p_sample_loop(
                y=x_cond_latent,
                context=context,
                clip_denoised=clip_denoised,
                sample_mid_step=True
            )

            decoded_imgs = [self.decode(img, cond=False).cpu() for img in imgs]
            decoded_one_step = [self.decode(img, cond=False).cpu() for img in one_step_imgs]

            return decoded_imgs, decoded_one_step

        else:
            x_latent = self.p_sample_loop(
                y=x_cond_latent,
                context=context,
                clip_denoised=clip_denoised,
                sample_mid_step=False
            )
            return self.decode(x_latent, cond=False)

    @torch.no_grad()
    def sample_vqgan(self, x):
        x_rec, _ = self.vqgan(x)
        return x_rec
