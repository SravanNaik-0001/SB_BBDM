import torch.nn as nn


class EMA:
    def __init__(self, ema_decay):
        super().__init__()
        self.ema_decay = ema_decay
        self.backup = {}
        self.shadow = {}

    def register(self, current_model: nn.Module):
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                # store both the raw name and the variant with/without 'module.' prefix
                self.shadow[name] = param.data.clone()
                if name.startswith('module.'):
                    short = name[len('module.'):]
                    if short not in self.shadow:
                        self.shadow[short] = param.data.clone()
                else:
                    mod_name = 'module.' + name
                    if mod_name not in self.shadow:
                        self.shadow[mod_name] = param.data.clone()

    def reset_device(self, current_model: nn.Module):
        for name, param in current_model.named_parameters():
            if not param.requires_grad:
                continue
            # prefer exact key, otherwise try alternate variants
            if name in self.shadow:
                self.shadow[name] = self.shadow[name].to(param.data.device)
            elif name.startswith('module.') and name[len('module.') : ] in self.shadow:
                key = name[len('module.') :]
                self.shadow[key] = self.shadow[key].to(param.data.device)
            elif ('module.' + name) in self.shadow:
                key = 'module.' + name
                self.shadow[key] = self.shadow[key].to(param.data.device)

    def update(self, current_model: nn.Module, with_decay=True):
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                # find matching shadow entry (handle possible 'module.' prefix mismatch)
                key = None
                if name in self.shadow:
                    key = name
                elif name.startswith('module.') and name[len('module.'):] in self.shadow:
                    key = name[len('module.'):]
                elif ('module.' + name) in self.shadow:
                    key = 'module.' + name

                if key is None:
                    # parameter was not registered (maybe newly added) -> auto-register it
                    # initialize shadow with current parameter values (on same device)
                    self.shadow[name] = param.data.clone()
                    if name.startswith('module.'):
                        short = name[len('module.'):]
                        if short not in self.shadow:
                            self.shadow[short] = param.data.clone()
                    else:
                        mod_name = 'module.' + name
                        if mod_name not in self.shadow:
                            self.shadow[mod_name] = param.data.clone()
                    key = name

                if with_decay:
                    new_average = (1.0 - self.ema_decay) * param.data + self.ema_decay * self.shadow[key]
                else:
                    new_average = param.data
                self.shadow[key] = new_average.clone()

    def apply_shadow(self, current_model: nn.Module):
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                # choose matching shadow key if available
                key = None
                if name in self.shadow:
                    key = name
                elif name.startswith('module.') and name[len('module.'):] in self.shadow:
                    key = name[len('module.'):]
                elif ('module.' + name) in self.shadow:
                    key = 'module.' + name

                # backup current param data for restoration
                self.backup[name] = param.data.clone()
                if key is not None:
                    param.data = self.shadow[key].clone()
                # else: no shadow available, leave param as-is

    def restore(self, current_model: nn.Module):
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                if name in self.backup:
                    param.data = self.backup[name]
                # else: nothing to restore for this parameter
        self.backup = {}
