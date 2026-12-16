import torch
from torch.nn.functional import grid_sample


def _features(tracker, tokens, images, query):
    from pi4.models.layers import feature_pyramid

    h, w = images.shape[-2:]
    frames = []
    for rgb, batch in zip(images.split(8), tokens.split(8), strict=True):
        rgb = tracker.rgb_encoder(rgb)
        for frame, color in zip(batch.split(1), rgb.split(1), strict=True):
            pyramid = feature_pyramid(tracker.proj(frame), h, w, 4)
            features = tracker.motion_features(pyramid)[0].to(color.dtype)
            frames.append(tracker.head.fmap_conv(torch.cat((features, color), 1)))
    return torch.cat(frames[query:] + frames[:query]).contiguous()


def _refine(head, features, reference, state, flow, base):
    from pi4.models.heads.tracking import warp

    warped = warp(features, base + flow).to(features.dtype)
    inputs = head.warp_linear(
        torch.cat((reference, warped, state, flow.to(features.dtype)), 1)
    )
    refined = head.refine_net(inputs[None])[0]
    return head.refine_transform(torch.cat((refined, state), 1))


def track(tracker, tokens, images, query, seeds):
    """Sample full-resolution displacements and probabilities at subpixel queries."""
    from pi4.models.heads.tracking import convex_upsample, coordinate_grid

    x = _features(tracker, tokens, images, query)
    n, _, h, w = x.shape
    head = tracker.head
    base = coordinate_grid(1, h, w, x.device)
    ref = x[:1].expand_as(x)
    state = head.hidden_conv(torch.cat((ref, x), 1))
    flow = base.new_zeros(n, 2, h, w)
    for _ in range(5):
        state = _refine(head, x, ref, state, flow, base)
        with torch.autocast("cuda", enabled=False):
            delta = head.flow_head(state.float())
            flow += delta[:, :2]

    with torch.autocast("cuda", enabled=False):
        weights = 0.25 * head.upsample_weight(state.float())
        offsets, scores = convex_upsample(flow, delta[:, 2:], weights)
    # Fix the query to its original pixel before subpixel sampling.
    offsets -= offsets[:1].clone()
    field = torch.cat((offsets, scores.sigmoid()), 1)
    grid = (seeds + 0.5) / seeds.new_tensor((w, h)) - 1
    obs = grid_sample(
        field, grid.expand(n, 1, -1, 2), padding_mode="border", align_corners=False
    )
    return obs[:, :, 0].transpose(1, 2).roll(query, 0)
