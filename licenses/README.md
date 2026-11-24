# Sources and licenses

VGGT-Long++ uses the top-level [VGGT License](../LICENSE.txt). The implementations below retain their original terms and copyright notices.

| Implementation | Source and revision | License |
| --- | --- | --- |
| `vggt_long_plus_plus/models/pi3/` | [Pi3](https://github.com/yyfz/Pi3), `9fa3ddb3f8d53041f8b2738df404f62223bbaa7b` | [BSD 3-Clause](pi3.BSD-3-Clause.txt) |
| `vggt_long_plus_plus/models/pi3/models/dinov2/` | [DINOv2](https://github.com/facebookresearch/dinov2), as included in the Pi3 revision above | [Apache 2.0](encoder.Apache-2.0.txt) |
| `vggt_long_plus_plus/models/pi3/models/layers/pos_embed.py` | [CroCo](https://github.com/naver/croco), `5d4dbc920b4cc0dac66bef0ce6876b58f1c82deb` | [CC BY-NC-SA 4.0](rotary.CC-BY-NC-SA-4.0.txt) |
| `vggt_long_plus_plus/models/retrieval/` | [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long), `c160869d1d99c96bb227f414afb3bc68c29c9a76` | [VGGT License](../LICENSE.txt) |
| `vggt_long_plus_plus/models/retrieval/dino/` | [DINOv2](https://github.com/facebookresearch/dinov2), as included in the retrieval revision above | [Apache 2.0](encoder.Apache-2.0.txt) |
| `vggt_long_plus_plus/models/retrieval/aggregators/salad.py` | [SALAD](https://github.com/serizba/salad), as included in the retrieval revision above | [GPL 3.0](aggregator.GPL-3.0.txt) |
| `vggt_long_plus_plus/datasets/indoor_source.py`, `vggt_long_plus_plus/storage/rgbd.py`, `vggt_long_plus_plus/evaluation/indoor_rgbd/metrics.py` | Adapted from [LingBot-Map](https://github.com/Robbyant/lingbot-map), `b9dd1b1de535e6d36e777fb42b8433c781bfd783` | [Apache 2.0](evaluation.Apache-2.0.txt) |
| `vggt_long_plus_plus/datasets/oxford_spires.py` | Adapted from [LingBot-Map preprocessing](https://github.com/Robbyant/lingbot-map), `bfcd0f20383d3a35cc9757a36ab1d5b6e5064df4` | [Apache 2.0](evaluation.Apache-2.0.txt) |
| Depth registration in `vggt_long_plus_plus/datasets/depth_projection.py` | [SimpleRecon](https://github.com/nianticlabs/simplerecon), `113b825084cc62166c6f5584d526650928127317` | [SimpleRecon terms](depth-registration.SimpleRecon.txt) |

Model integration adds local checkpoint loading, package-qualified imports, attention execution and LoRA support. Evaluation integration keeps the source pixel-grid conventions, similarity alignment and nearest-neighbor metrics, with direct data readers and bounded-batch preparation. Oxford preprocessing retains the source rectification, timestamp association and camera transformation rules.

Trajectory evaluation follows the LingBot-Map revision listed above. VBR preparation follows the camera/LiDAR timestamp association used by [LoGeR](https://github.com/Junyi42/LoGeR). Loop retrieval draws on temporal exclusion and chord-to-arc screening in [CLoSeR](https://github.com/MoyangLi00/CLoSeR), with causal chunk-pair suppression.

Pretrained weights and benchmark datasets retain the terms of their providers. The original Pi3 weights are distributed under CC BY-NC 4.0.
