"""Shared PyTorch optimizer step used by task-specific training loops."""
import torch


def step(loss, optimizer, *, max_grad_norm=None):
    """Backpropagate a scalar objective and apply one update, optionally clipping gradients."""
    if loss.ndim != 0 or not torch.isfinite(loss.detach()):
        raise ValueError("training objective must be a finite scalar")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if max_grad_norm is not None:
        parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
