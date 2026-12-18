import numpy as np
import torch
from torch.nn import functional as F


def _offset(gray, xy):
    """Fit one subpixel displacement between the query and handoff patches."""
    h, w = gray.shape[-2:]
    axis = torch.arange(-3, 4, device=gray.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    pixels = xy[:, :, None] + torch.stack((x, y), -1).reshape(-1, 2)
    grid = (pixels + 0.5) / xy.new_tensor((w / 2, h / 2)) - 1
    tiles = F.grid_sample(gray, grid, padding_mode="border", align_corners=False)
    ref, target = tiles[:, 0].unflatten(-1, (7, 7))

    mean = (ref + target) * 0.5
    gx = (mean[:, 1:-1, 2:] - mean[:, 1:-1, :-2]) * 0.5
    gy = (mean[:, 2:, 1:-1] - mean[:, :-2, 1:-1]) * 0.5
    residual = (ref - target)[:, 1:-1, 1:-1]
    patch = torch.stack((gx, gy, residual), dim=1).flatten(-2)
    # Centering eliminates the unknown brightness offset.
    patch -= patch.mean(-1, keepdim=True)
    with torch.autocast("cuda", enabled=False):
        normal = (patch @ patch.mT) / patch.shape[-1]

    # This ridge bounds the step norm by one pixel.
    ridge = 1 + normal[:, 2, 2] * 0.25
    xx, cross, bx = normal[:, 0].unbind(1)
    _, yy, by = normal[:, 1].unbind(1)
    xx, yy = xx + ridge, yy + ridge
    det = xx * yy - cross.square()
    return torch.stack((yy * bx - cross * by, xx * by - cross * bx), -1) / det[:, None]


def _handoff(images, tracks):
    h, w = images.shape[-2:]
    points, scores = tracks[1].split(2, -1)
    limit = points.new_tensor((w - 1, h - 1))
    inside = ((points >= 0) & (points <= limit)).all(-1)
    keep = (inside & (scores >= 0.5).all(-1)).nonzero(as_tuple=True)[0]
    end = points[keep]
    if len(keep):
        gray = images.mean(1, keepdim=True).mul_(255)
        shifts = [_offset(gray, tracks[:, ids, :2]) for ids in keep.split(8192)]
        end.add_(torch.cat(shifts)).clamp_min_(0)
    return keep, end.minimum(limit)


class MotionStream:
    """Carry visible tracks across the shared query frame."""

    def __init__(self):
        self.carry = None

    def _seeds(self, frame, mask):
        h, w = mask.shape
        new = mask >= 0.5
        if self.carry is not None:
            ids, points = self.carry
            # Each carried query samples the corners of its bilinear footprint.
            x, y = torch.stack((points.floor(), points.ceil())).long().unbind(-1)
            new[y[:, None], x[None, :]] = False

        y, x = new.nonzero(as_tuple=True)
        keys = (frame * h + y) * w + x
        seeds = torch.stack((x, y), -1).float()
        if self.carry is None:
            return keys, seeds
        free = h * w - len(ids)
        if len(keys) > free:
            best = mask[y, x].topk(free).indices
            keys, seeds = keys[best], seeds[best]
        return torch.cat((ids, keys)), torch.cat((points, seeds))

    def advance(self, frames, images, mask, predict):
        count = len(frames)
        keys, seeds = self._seeds(frames[0], mask[0])
        self.carry = None
        if len(keys):
            tracks = predict(seeds)
            tracks[..., :2] += seeds
            obs = tracks[:count]
            if len(tracks) > count:
                keep, points = _handoff(images[[0, count]], tracks[[0, count]])
                self.carry = keys[keep], points
                # Equal increments minimize the squared change in frame displacements.
                delta = points - tracks[count, keep, :2]
                phase = torch.arange(count, device=images.device) / count
                obs[:, keep, :2] += phase[:, None, None] * delta
        else:
            obs = mask.new_empty(count, 0, 4)

        moving = mask >= 0.5
        rgb = images[:count].permute(0, 2, 3, 1)[moving]
        return dict(
            frames=np.asarray(frames),
            ids=keys.cpu().numpy(),
            xy=obs[..., :2].cpu().numpy(),
            scores=(obs[..., 2:] * 255).round().byte().cpu().numpy(),
            dynamic=moving.cpu().numpy(),
            rgb=(rgb * 255).round().byte().cpu().numpy(),
        )
