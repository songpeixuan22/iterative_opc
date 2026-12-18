"""Differentiable image-space losses for ILT supervision."""


def printed_gradient_loss(printed, target):
    """Match signed one-pixel forward differences, averaging x/y MSE.

    Use valid neighbors only: image borders are not wrapped or zero-padded.
    Inputs are soft-resist prints and feature-high target layouts, both [H,W].
    """
    if printed.ndim != 2 or printed.shape != target.shape or min(printed.shape) < 2:
        raise ValueError("Printed/target must have the same [H,W] shape with H,W >= 2")
    dx = (printed[:, 1:] - printed[:, :-1]) - (target[:, 1:] - target[:, :-1])
    dy = (printed[1:, :] - printed[:-1, :]) - (target[1:, :] - target[:-1, :])
    return 0.5 * (dx.square().mean() + dy.square().mean())
