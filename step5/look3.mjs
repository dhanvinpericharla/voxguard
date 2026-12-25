// One quick look at the page in Chrome: load, check one example, take pictures.   usage: node look3.mjs url out_prefix [example number] [width]
import { createRequire } from "module";
const require = createRequire("/opt/npm-tools/");
const { chromium } = require("playwright");
const [, , U, out, n = "0", w = "1280"] = process.argv;
const b = await chromium.launch({
    executablePath: "/usr/bin/google-chrome",
    args: ["--no-sandbox", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"],
  }),
  c = await b.newContext({ viewport: { width: +w, height: 900 } }),
  p = await c.newPage();
p.on("console", (m) => console.log("console", m.type(), m.text().slice(0, 300)));
p.on("pageerror", (e) => console.log("ERROR", e.message));
const t = Date.now();
await p.goto(U);
await p.waitForTimeout(1500);
console.log(
  "ear state:",
  await p.textContent("#ear-state"),
  "| isolated",
  await p.evaluate(() => crossOriginIsolated),
);
await p.screenshot({ path: out + "_start.png" });
await p.waitForFunction(() => document.getElementById("version").textContent !== "", null, {
  timeout: 300000,
});
console.log("ready after", Date.now() - t, "ms");
await p.locator("#examples button").nth(+n).click();
await p.waitForTimeout(700);
await p.screenshot({ path: out + "_work.png" });
const t2 = Date.now();
await p.waitForFunction(() => !document.getElementById("truth").hidden, null, { timeout: 300000 });
console.log(
  "answer after",
  Date.now() - t2,
  "ms:",
  await p.textContent("#word"),
  "|",
  await p.textContent("#sure"),
  "|",
  await p.textContent("#truth"),
);
await p.waitForTimeout(500);
await p.screenshot({ path: out + "_answer.png", fullPage: false });
await p.evaluate(() => document.getElementById("why").scrollIntoView());
await p.waitForTimeout(300);
await p.screenshot({ path: out + "_why.png" });
await b.close();
