import { createRequire } from "module";
import fs from "fs";
const require = createRequire("/opt/npm-tools/");
const { chromium } = require("playwright");
const svg = fs.readFileSync("../site/icon.svg", "utf8").replace(/<style>.*?<\/style>/, ""),
  b = await chromium.launch({ executablePath: "/usr/bin/google-chrome", args: ["--no-sandbox"] });
for (const s of [192, 512]) {
  const p = await b.newPage({ viewport: { width: s, height: s } });
  await p.setContent(
    `<body style="margin:0;background:#cfe6e2;color:#0d2b2f;display:grid;place-items:center;height:100vh">${svg.replace("<svg ", `<svg height="${s * 0.58}" `)}</body>`,
  );
  await p.screenshot({ path: `../site/icon-${s}.png` });
  await p.close();
}
await b.close();
