"use strict";

class SpeechInput {
  constructor({button, status, textarea, getToken, onTranscript, onError, onInvalidToken}) {
    Object.assign(this, {button, status, textarea, getToken, onTranscript, onError, onInvalidToken});
    this.epoch = 0;
    this.enabled = false;
    this.controls(false);
    button.addEventListener("click", () => this.recorder?.state === "recording" ? this.stop() : this.start());
    window.addEventListener("pagehide", () => this.cancel());
  }
  controls(enabled) {
    this.enabled = enabled;
    // 录音期间始终允许停止；识别期间避免重复提交音频。
    this.button.disabled = this.recorder?.state === "recording" ? false : !enabled || !!this.busy;
  }
  cancel() {
    this.epoch++;
    clearTimeout(this.timer);
    this.abort?.abort();
    this.stop();
    this.busy = false;
    this.button.textContent = "麦克风";
    this.controls(this.enabled);
  }
  stop() {
    clearTimeout(this.timer);
    if (this.recorder?.state === "recording") this.recorder.stop();
    this.media?.getTracks().forEach(track => track.stop());
  }
  async start() {
    if (this.busy || !this.enabled || !this.getToken()) return;
    const epoch = ++this.epoch;
    this.busy = true;
    this.button.disabled = true;
    this.status.textContent = "等待麦克风授权";
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw new Error("浏览器不支持录音，请使用 localhost 上的现代浏览器");
      const mime = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"].find(type => MediaRecorder.isTypeSupported(type));
      if (!mime) throw new Error("浏览器没有支持的录音格式");
      const media = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true}});
      if (epoch !== this.epoch) { media.getTracks().forEach(track => track.stop()); return; }
      this.media = media;
      const recorder = this.recorder = new MediaRecorder(media, {mimeType: mime});
      const chunks = [];
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onerror = () => { this.cancel(); this.onError("录音失败，请重新尝试"); };
      recorder.onstop = async () => {
        if (epoch !== this.epoch) return;
        this.button.disabled = true;
        this.button.textContent = "识别中";
        this.status.textContent = "本地识别中，首次使用会下载模型";
        try {
          const blob = new Blob(chunks, {type: mime});
          if (!blob.size || blob.size > 5 * 1024 * 1024) throw new Error("录音为空或超过 5 MiB");
          this.abort = new AbortController();
          const response = await fetch("/api/transcribe", {method: "POST", headers: {"Content-Type": mime, "X-VehicleMind-Token": this.getToken()}, body: blob, signal: this.abort.signal});
          const result = await response.json();
          if (!response.ok) {
            if (result.code === "TOKEN_INVALID") {
              await this.onInvalidToken();
              return;
            }
            throw new Error(result.error || "语音识别失败");
          }
          if (epoch !== this.epoch) return;
          this.textarea.value = result.text;
          this.onTranscript(result.utterance_id);
          this.status.textContent = `识别完成 · ${result.duration_seconds.toFixed(1)} 秒 · 请核对文字后发送`;
        } catch (error) { if (epoch === this.epoch && error.name !== "AbortError") { this.status.textContent = "识别失败"; this.onError(error.message); } }
        finally { if (epoch === this.epoch) { this.busy = false; this.button.textContent = "麦克风"; this.controls(this.enabled); } }
      };
      recorder.start();
      this.button.disabled = false;
      this.button.textContent = "停止录音";
      this.status.textContent = "正在录音，最多 30 秒；点击停止后识别";
      this.timer = setTimeout(() => this.stop(), 29000);
    } catch (error) { this.cancel(); this.status.textContent = "无法录音"; this.onError(error.message); }
  }
}
