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
            cuda_count = torch.cuda.device_count()
            if self.args.use_gpu:
                gpu_id = int(self.args.gpu)
                if gpu_id < 0 or gpu_id >= cuda_count:
                    print(f'[WARN] Requested cuda:{gpu_id}, but only {cuda_count} visible CUDA device(s). '
                          f'Falling back to cuda:0.')
                    gpu_id = 0
                    self.args.gpu = 0
                device = torch.device(f'cuda:{gpu_id}')
                print(f'Use GPU: cuda:{gpu_id} (visible_cuda_count={cuda_count})')
            else:
                device = torch.device('cpu')
                print('Use CPU')
        else:
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = torch.device('mps')
                print('Use MPS')
            else:
                device = torch.device('cpu')
                print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
