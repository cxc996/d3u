import os
import torch
import numpy as np
from model9_NS_transformer.condition_models import ns_Transformer, PatchTST_TS, SVQ

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.cond_model_dict = {
            'ns_Transformer': ns_Transformer,
            'PatchTST': PatchTST_TS,
            'SVQ': SVQ
        }
        self.device = self._acquire_device()
        model, cond_pred_model = self._build_model()
        self.model = model.to(self.device)
        self.cond_pred_model = cond_pred_model.to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None, None, None

    def _acquire_device(self):
        if torch.cuda.is_available():
            if self.args.use_gpu:
                requested_gpu = int(self.args.gpu)
                visible_gpu_count = torch.cuda.device_count()
                if not self.args.use_multi_gpu and requested_gpu >= visible_gpu_count:
                    print(f'[WARN] Requested gpu={requested_gpu}, but only {visible_gpu_count} visible CUDA device(s). Fallback to cuda:0.')
                    requested_gpu = 0
                    self.args.gpu = 0
                device = torch.device('cuda:{}'.format(requested_gpu))
                print('Use GPU: cuda:{}'.format(requested_gpu))
            else:
                device = torch.device('cpu')
                print('Use CPU')
        else:
            device_name = f'mps:0'
            device = torch.device(device_name)
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
