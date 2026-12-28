import math
from collections import deque

import torch


class TemporalEnsembler:
    """
    支持任意重规划步长 (replan_stride) 的时序动作平滑器。
    保留历次预测未走完的动作块，对同一时刻的多份重叠预测做余弦渐入渐出与指数加权融合。
    """

    def __init__(
        self,
        replan_stride: int = 10,
        ensemble_horizon: int = 30,
        exp_coeff: float = 0.03,
    ):
        self.replan_stride = max(1, replan_stride)
        # 确保融合窗口至少能覆盖两段相邻预测，留出重叠交接区
        self.ensemble_horizon = max(ensemble_horizon, 2 * self.replan_stride)
        self.exp_coeff = exp_coeff
        self.reset()

    def reset(self):
        self._chunks = deque()  # 元素格式: (预测发生时的步数 start_step, 动作块张量 [B, H, D])
        self._step = 0

    def add_chunk(self, chunk: torch.Tensor):
        """在重规划时刻塞入新预测的完整动作块，输入形状: (B, chunk_size, action_dim)"""
        horizon = min(chunk.shape[1], self.ensemble_horizon)
        self._chunks.append((self._step, chunk[:, :horizon, :].detach()))

    def step(self) -> torch.Tensor:
        """输出当前步融合后的平滑动作，返回形状: (B, action_dim)"""
        # 1. 剔除已经走完有效窗口的老动作块
        while self._chunks and (self._step - self._chunks[0][0]) >= self._chunks[0][1].shape[1]:
            self._chunks.popleft()

        if not self._chunks:
            raise RuntimeError("TemporalEnsembler 缓冲区为空，请先调用 add_chunk()。")

        # 开局第一段尚未产生重叠时，直接按步取出
        if len(self._chunks) == 1:
            start_t, chunk = self._chunks[0]
            action = chunk[:, self._step - start_t, :]
            self._step += 1
            return action

        # 2. 对覆盖当前时刻的所有新老动作块计算平滑权重
        candidates = []
        weights = []
        ramp = self.replan_stride + 1

        for start_t, chunk in self._chunks:
            age = self._step - start_t  # 该动作块诞生至今已走过的步数
            horizon = chunk.shape[1]
            candidates.append(chunk[:, age, :])

            # 新规划动作块余弦渐入（消除每 K 步重规划瞬间的接缝顿挫）
            if start_t == 0 or age >= self.replan_stride:
                fade_in = 1.0
            else:
                fade_in = math.sin(0.5 * math.pi * (age + 1) / ramp) ** 2

            # 老动作块到期前余弦渐出（消除移出缓冲区时的尾端跳变）
            rem = horizon - age
            if rem >= ramp:
                fade_out = 1.0
            else:
                fade_out = math.sin(0.5 * math.pi * rem / ramp) ** 2

            # 叠加上指数衰减，适度偏向更近期的视觉观测
            w = fade_in * fade_out * math.exp(-self.exp_coeff * age)
            weights.append(w)

        w_tensor = torch.tensor(weights, device=candidates[0].device, dtype=candidates[0].dtype)
        w_tensor = w_tensor / (w_tensor.sum() + 1e-8)

        stacked = torch.stack(candidates, dim=0)  # (重叠块数, B, D)
        ensembled_action = (stacked * w_tensor.view(-1, 1, 1)).sum(dim=0)
        self._step += 1
        return ensembled_action
