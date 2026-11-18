# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""RTL-SDR (rtl_sdr コマンド) の生 IQ ファイル読み込み
フォーマット: uint8 の I,Q,I,Q,... (中心値 127.5)
"""
import numpy as np


class IQFile:
    def __init__(self, path: str, fmt: str = "u8"):
        self.fmt = fmt
        if fmt == "u8":
            self.raw = np.memmap(path, dtype=np.uint8, mode="r")
        elif fmt == "i8":
            self.raw = np.memmap(path, dtype=np.int8, mode="r")
        elif fmt == "f32":
            self.raw = np.memmap(path, dtype=np.float32, mode="r")
        else:
            raise ValueError(fmt)
        self.n = len(self.raw) // 2

    def read(self, start: int, count: int) -> np.ndarray:
        """start サンプル目から count サンプルを complex64 で返す"""
        start = int(start)
        count = int(count)
        if start < 0 or start + count > self.n:
            raise EOFError
        r = self.raw[2 * start: 2 * (start + count)].astype(np.float32)
        if self.fmt == "u8":
            r -= 127.5
        return r.view(np.complex64)
