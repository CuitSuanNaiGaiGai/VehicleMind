"""本地语音转写；只输出最终文字，不执行车机操作。"""

from __future__ import annotations

import importlib.util
import io
import os
import threading
import time


class SpeechError(ValueError):
    """语音请求或运行环境不可用。"""


class SpeechRecognizer:
    def __init__(self):
        self.model_name = os.getenv("VEHICLEMIND_ASR_MODEL", "small")
        self.model = None
        self.lock = threading.Lock()

    def status(self):
        return {
            "enabled": importlib.util.find_spec("faster_whisper") is not None,
            "ready": self.model is not None,
            "model": self.model_name,
            "device": "cpu",
            "compute_type": "int8",
            "max_seconds": 30,
        }

    def transcribe(self, data: bytes):
        if not self.status()["enabled"]:
            raise SpeechError("语音依赖未安装，请运行 uv sync --extra speech")
        if not self.lock.acquire(blocking=False):
            raise SpeechError("语音识别正在处理中，请稍后重试")
        try:
            import av
            import numpy as np
            from faster_whisper import WhisperModel

            started = time.monotonic()
            chunks = []
            count = 0
            try:
                with av.open(io.BytesIO(data), mode="r") as container:
                    resampler = av.AudioResampler(
                        format="s16", layout="mono", rate=16000
                    )
                    for frame in container.decode(audio=0):
                        for output in resampler.resample(frame):
                            samples = output.to_ndarray().flatten()
                            count += len(samples)
                            if count > 30 * 16000:
                                raise SpeechError("音频时长不能超过 30 秒")
                            chunks.append(samples)
                    for output in resampler.resample(None):
                        chunks.append(output.to_ndarray().flatten())
            except SpeechError:
                raise
            except Exception as error:
                raise SpeechError("音频格式无效或无法解码") from error
            if not chunks:
                raise SpeechError("音频为空")
            audio = np.concatenate(chunks).astype(np.float32) / 32768.0
            if len(audio) > 30 * 16000:
                raise SpeechError("音频时长不能超过 30 秒")
            if float(np.sqrt(np.mean(audio * audio))) < 0.001:
                raise SpeechError("未检测到有效声音，请重新录音")
            if self.model is None:
                self.model = WhisperModel(
                    self.model_name, device="cpu", compute_type="int8"
                )
            segments, info = self.model.transcribe(
                audio,
                language="zh",
                vad_filter=True,
                condition_on_previous_text=False,
                beam_size=5,
                initial_prompt="请用简体中文转写。智能座舱词汇：主驾、副驾、温度、座椅加热、除雾、音量、导航。",
            )
            items = [
                {"start": s.start, "end": s.end, "text": s.text.strip()}
                for s in segments
            ]
            text = "".join(s["text"] for s in items).strip()
            if not text:
                raise SpeechError("未识别到有效语音，请重新录音")
            return {
                "text": text,
                "segments": items,
                "duration_seconds": len(audio) / 16000,
                "latency_ms": round((time.monotonic() - started) * 1000),
                "language": info.language,
                "model": self.model_name,
                "final": True,
            }
        finally:
            self.lock.release()
