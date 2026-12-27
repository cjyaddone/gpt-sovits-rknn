// Run against the streaming WebUI with a Ri05 reference. Requires Playwright Chromium.
const { chromium } = require("playwright");
const fs = require("node:fs");
const path = require("node:path");
const cases = require("./ten-inputs.json");
const url = process.argv[2] || "http://127.0.0.1:7865";
const output = process.argv[3] || "build/playback.json";

async function run() {
  const browser = await chromium.launch({headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1320, height:960}});
    await page.addInitScript(() => {
      // Time from form submission to the output clock crossing the first scheduled sample.
      document.addEventListener("submit", event => {
        if (event.target.id === "synthesis") window.timing = { start: performance.now() };
      }, true);
      const start = AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start = function(when, ...args) {
        const t = window.timing;
        const ctx = this.context;
        const result = start.call(this, when, ...args);
        if (t && t.scheduledMs == null) {
          t.scheduledMs = performance.now() - t.start;
          t.bufferMs = 1000 * (when - ctx.currentTime);
          const timer = setInterval(() => {
            const stamp = ctx.getOutputTimestamp();
            if (stamp.contextTime >= when) {
              t.playbackMs = stamp.performanceTime - 1000 * (stamp.contextTime - when) - t.start;
              clearInterval(timer);
            } else if (ctx.state === "closed") clearInterval(timer);
          }, 5);
        }
        return result;
      };
    });
    await page.goto(url);
    await page.waitForSelector('#health[data-state="ready"]', {timeout:90000});
    if (await page.inputValue("#voice") !== "stream") throw Error("Choose the streaming endpoint");
    await page.selectOption("#language", "ja");
    await page.fill("#seed","876");
    const rows = [];
    for (let repeat=0; repeat<=3; repeat++) {
      for (const [name, input] of Object.entries(cases)) {
        await page.fill("#text", input.text);
        const submitted = page.waitForResponse(r => r.request().method()==="POST" && r.url().endsWith("/api/jobs"));
        await page.click("#generate");
        const job = await (await submitted).json();
        if (!job.id) throw Error("Request rejected");
        await page.waitForFunction(() => window.timing?.playbackMs > 0, null, {timeout:30000});
        await page.waitForSelector('#result-state[data-status="done"]', {timeout:90000});
        const res = await page.request.get(new URL("/api/jobs/"+job.id,url).href);
        const final = await res.json();
        if (final.status !== "done") throw Error("Job did not complete");
        const {scheduledMs,bufferMs,playbackMs} = await page.evaluate(() => window.timing);
        const row = {case:name, repeat, seed:job.seed, language:job.language,
          browser:browser.version(), duration_s:final.metrics.duration_s, first_pcm_ms:final.metrics.first_pcm_ms,
          scheduled_ms:scheduledMs, buffer_ms:bufferMs, playback_ms:playbackMs};
        console.log(row.case,repeat,row.duration_s,row.playback_ms);
        if (repeat) {
          rows.push(row);
          fs.mkdirSync(path.dirname(output), {recursive:true});
          fs.writeFileSync(output, JSON.stringify(rows,null,2)+"\n");
        }
        await page.waitForSelector("#live", {state:"hidden",timeout:45000});
      }
    }
  } finally { await browser.close(); }
}
run().catch(error => { console.error(error); process.exitCode=1; });
