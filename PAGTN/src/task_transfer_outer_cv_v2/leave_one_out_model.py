"""PAGTN MTL model whose objective omits exactly one source endpoint."""

from __future__ import annotations

import torch

from model import PAGTNLightning
from protocol import TASK_ORDER, active_weights, task_index


class PAGTNLeaveOneTaskOut(PAGTNLightning):
    """Eight-output PAGTN with one endpoint excluded from optimization."""

    def __init__(self, *, omitted_task: str, **kwargs):
        if omitted_task not in TASK_ORDER:
            raise ValueError(f"Unknown omitted endpoint: {omitted_task}")
        supplied = tuple(kwargs.pop("task_weights"))
        expected = active_weights(omitted_task)
        if supplied != expected:
            raise ValueError(f"Task weights differ from protocol: {supplied} != {expected}")
        super().__init__(n_tasks=len(TASK_ORDER), task_weights=supplied, **kwargs)
        self.omitted_task = omitted_task
        self.omitted_task_idx = task_index(omitted_task)

    def on_validation_epoch_end(self):
        mae_per_task = self._val_abs_sum / (self._val_count + 1e-8)
        retained = self._val_count > 0
        retained[self.omitted_task_idx] = False
        if int(retained.sum().item()) != len(TASK_ORDER) - 1:
            raise RuntimeError("Inner validation lacks a retained endpoint")

        val_loss = self._val_loss_num / (self._val_loss_den + 1e-8)
        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, sync_dist=False)
        for index in range(len(TASK_ORDER)):
            self.log(
                f"val_mae_task{index}", mae_per_task[index],
                on_epoch=True, prog_bar=False, sync_dist=False,
            )
            self.log(
                f"val_count_task{index}", self._val_count[index],
                on_epoch=True, prog_bar=False, sync_dist=False,
            )
        self.log(
            "val_mae_avg_active", mae_per_task[retained].mean(),
            on_epoch=True, prog_bar=True, sync_dist=False,
        )
