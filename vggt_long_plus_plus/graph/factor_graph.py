from __future__ import annotations

from vggt_long_plus_plus.geometry.sim3 import Sim3

from .factors import Factor, NodeKey
from .nodes import FrameNode


class FactorGraph:
    def __init__(self):
        self.frame_nodes: dict[int, FrameNode] = {}
        self.factors: list[Factor] = []

    def add_frame(self, node: FrameNode) -> None:
        self.frame_nodes[node.frame_id] = node

    def add_factor(self, factor: Factor) -> None:
        self.factors.append(factor)

    def has_node(self, key: NodeKey) -> bool:
        return key[0] == "frame" and key[1] in self.frame_nodes

    def __getitem__(self, key: NodeKey) -> Sim3:
        return self.frame_nodes[key[1]].T_sim3

    def __setitem__(self, key: NodeKey, value: Sim3) -> None:
        self.frame_nodes[key[1]].T_sim3 = value

    def variable_keys(self) -> list[NodeKey]:
        return [
            ("frame", idx)
            for idx, node in sorted(self.frame_nodes.items())
            if not node.fixed
        ]
