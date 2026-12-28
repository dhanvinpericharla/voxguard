// Runs inside the live page (in the browser's developer tools). Gives the packs of live_check.py to the page's own worker and collects the answers.
// Step 1: run this file. Step 2: choose the packs with the new button in the top left corner, all together or one after the other. Step 3: run vgRun(). Step 4: when window.vgState says "finished", copy window.vgAnswers into answers.txt.
const box = Object.assign(document.createElement("input"), { type: "file", multiple: true });
box.style.cssText = "position:fixed;top:0;left:0;z-index:99";
document.body.append(box);
window.vgPacks = [];
box.onchange = async () => {
  for (const f of box.files) window.vgPacks.push(await f.arrayBuffer());
  window.vgState = `${window.vgPacks.length} packs are here`;
};
window.vgRun = async () => {
  const sounds = [];
  for (const all of window.vgPacks) {
    const v = new DataView(all),
      n = v.getUint32(0, true),
      first = v.getUint32(4, true);
    let at = 8 + 4 * n;
    for (let i = 0; i < n; i++) {
      const size = v.getUint32(8 + 4 * i, true);
      sounds.push([first + i, all.slice(at, at + size)]);
      at += size;
    }
  }
  const worker = new Worker("worker.js", { type: "module" }),
    answers = [];
  let done;
  const next = () => new Promise((yes) => (done = yes));
  worker.onmessage = ({ data }) => ["ready", "answer", "problem"].includes(data.type) && done(data);
  const { where } = await next();
  for (const [nr, file] of sounds.sort((a, b) => a[0] - b[0])) {
    const sound = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(file),
      samples = Float32Array.from(sound.getChannelData(0)),
      t = performance.now(),
      reply = next();
    worker.postMessage({ type: "check", id: nr + 1, samples, rate: sound.sampleRate }, [samples.buffer]);
    const m = await reply,
      ms = Math.round(performance.now() - t);
    answers.push(
      m.type === "answer"
        ? `${nr}${m.answer.word[0]}${+m.answer.p.toFixed(4)},${ms}`
        : `${nr}x${m.code},${ms}`,
    );
    window.vgState = `${answers.length} of ${sounds.length} on ${where}`;
  }
  worker.terminate();
  window.vgAnswers = answers.join(" ");
  window.vgState += ", finished";
};
