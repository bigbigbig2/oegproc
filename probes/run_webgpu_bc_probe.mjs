// Zero-dependency Node + Chromium WebGPU hardware runner for OEG-PROC v4 BC7/BC5 silicon probes.
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const jobArg = process.argv[2];
if (!jobArg) throw new Error("Usage: node probes/run_webgpu_bc_probe.mjs <job_dir_inside_artifacts>");
const jobDir = fs.realpathSync(jobArg);
const relJob = path.relative(repoRoot, jobDir);
if (!relJob || relJob.startsWith("..") || path.isAbsolute(relJob)) {
  throw new Error("Job directory must reside inside E:\\oegproc_v4: " + jobDir);
}
const modeArg = process.argv[3] || "";
const harnessMap = {
  "--material-band": "material_band_harness.js",
  "--material-support": "material_support_harness.js",
  "--material-prior": "material_prior_harness.js",
  "--material-phasor": "material_phasor_harness.js",
  "--material-s3": "material_s3_harness.js"
};
const harnessPath = path.join(__dirname, harnessMap[modeArg] || "bc_roundtrip_harness.js");

function findBrowserExe() {
  const envBrowser = process.env.OEGPROC_WEBGPU_BROWSER;
  const candidates = [
    ...(envBrowser ? [envBrowser] : []),
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe"
  ];
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  throw new Error("No WebGPU-capable Chromium/Edge executable found");
}

async function main() {
  const inputPayload = fs.readFileSync(path.join(jobDir, "inputs.json"), "utf8");
  const harnessCode = fs.readFileSync(harnessPath, "utf8").trim();
  const html = `<!doctype html><meta charset="utf-8"><script>
    const runHarness = ${harnessCode};
    async function execute() {
      const req = await (await fetch("/input")).json();
      const res = await runHarness(req);
      await fetch("/result", { method: "POST", body: JSON.stringify(res) });
    }
    execute().catch(err =>
      fetch("/result", { method: "POST", body: JSON.stringify({ error: String(err && err.stack ? err.stack : err) }) })
    );
  </script>`;

  let server = null;
  let browser = null;
  let timer = null;
  let finished = false;
  try {
    await new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(new Error("WebGPU probe timed out after 90s")), 90000);
      server = http.createServer((req, res) => {
        if (req.url === "/input") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(inputPayload);
          return;
        }
        if (req.url === "/result" && req.method === "POST") {
          let chunks = [];
          req.on("data", chunk => chunks.push(chunk));
          req.on("end", () => {
            res.writeHead(200);
            res.end("ok");
            try {
              const body = Buffer.concat(chunks).toString("utf8");
              const parsed = JSON.parse(body);
              if (parsed.error) throw new Error(parsed.error);
              fs.writeFileSync(path.join(jobDir, "output.json"), body, "utf8");
              finished = true;
              resolve();
            } catch (e) {
              reject(e);
            }
          });
          return;
        }
        if (req.url !== "/") {
          res.writeHead(404);
          res.end();
          return;
        }
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
        res.end(html);
      });
      server.on("error", reject);
      server.listen(0, "127.0.0.1", () => {
        const port = server.address().port;
        browser = spawn(
          findBrowserExe(),
          [
            "--user-data-dir=" + path.join(jobDir, "chrome_profile"),
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-timer-throttling",
            "--enable-unsafe-webgpu",
            "--enable-dawn-features=allow_unsafe_apis,disallow_unsafe_apis=false",
            `http://127.0.0.1:${port}/`
          ],
          { stdio: "ignore", windowsHide: true }
        );
        browser.on("error", reject);
        browser.on("exit", code => {
          if (!finished) reject(new Error("Browser exited prematurely with code " + code));
        });
      });
    });
  } finally {
    if (timer) clearTimeout(timer);
    if (server) {
      server.close();
      server.closeAllConnections?.();
    }
    if (browser && browser.exitCode === null) {
      try {
        browser.kill();
      } catch (_) {}
    }
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
