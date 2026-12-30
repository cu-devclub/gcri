"""Explicit epoch-boundary RNG preservation and safe Lightning wall-time rollover."""
from __future__ import annotations
import random
import time
import numpy as np
import torch
from pytorch_lightning.callbacks import Callback

class EpochRNGState(Callback):
    def __init__(self,generator,identity=None): self.generator=generator; self.identity=identity; self.pending_state=None
    def on_save_checkpoint(self,trainer,pl_module,checkpoint):
        if self.identity is not None: checkpoint['nested_final_identity']=self.identity
        checkpoint['nested_final_rng']={'python':random.getstate(),'numpy':np.random.get_state(),
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'train_generator':self.generator.get_state()}
    def on_load_checkpoint(self,trainer,pl_module,checkpoint):
        if self.identity is not None and checkpoint.get('nested_final_identity')!=self.identity:
            raise RuntimeError('Resume checkpoint belongs to another selected final fit or source revision.')
        state=checkpoint.get('nested_final_rng')
        if state is None: raise RuntimeError('Selected-final resume checkpoint lacks explicit RNG states.')
        self.pending_state=state
        random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
        if state['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])
        self.generator.set_state(state['train_generator'].cpu())
    def on_train_start(self,trainer,pl_module):
        # Lightning can consume the global RNG during trainer/loader restoration.
        # Lightning constructs an extra loader iterator while restoring a fit.
        # Restore all streams again after setup, before the epoch's actual
        # iterator is constructed, so this startup-only draw is not counted.
        state=self.pending_state
        if state is not None:
            random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
            if state['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])
            self.generator.set_state(state['train_generator'].cpu())
            self.pending_state=None

class EpochTimeGuard(Callback):
    def __init__(self,seconds):
        self.seconds=seconds; self.started=time.monotonic(); self.epoch_started=None; self.triggered=False
    def on_train_epoch_start(self,trainer,pl_module): self.epoch_started=time.monotonic()
    def on_train_epoch_end(self,trainer,pl_module):
        elapsed=time.monotonic()-self.started
        duration=time.monotonic()-(self.epoch_started or self.started)
        if elapsed+max(duration,300)>=self.seconds:
            self.triggered=True
            # Allocation rollover is a pause, not scientific early stopping.
            # Allow it before minimum epochs; completion guards still enforce
            # the original minimum across resumed epochs.
            trainer.fit_loop.min_epochs=0
            trainer.should_stop=True
