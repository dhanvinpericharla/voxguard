// SoundJudge: copies the raw microphone samples to the page. Runs on the browser's sound thread.
// Copyright (C) 2026 the SoundJudge team (written with Claude). License: GPL-3.0-or-later.
class Recorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.box = new Float32Array(2048);
    this.n = 0;
  }
  process([input]) {
    const x = input[0];
    if (x)
      for (let i = 0; i < x.length; i++) {
        this.box[this.n++] = input.length > 1 ? (x[i] + input[1][i]) / 2 : x[i];
        if (this.n === this.box.length) {
          this.port.postMessage(this.box.slice());
          this.n = 0;
        }
      }
    return true;
  }
}
registerProcessor("recorder", Recorder);
