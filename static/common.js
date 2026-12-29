// Shared camera + WebSocket client used by both UI versions.
const MAX_PENDING = 3; // frames sent but not answered yet; more than 1 hides the network delay of a remote server

export class WasteClient {
  constructor({ video, overlay, onDetections, fps = 30 }) {
    this.video = video;
    this.overlay = overlay;
    this.onDetections = onDetections;
    this.interval = 1000 / fps;
    this.capture = document.createElement("canvas");
    this.pending = 0;
    this.last = [];
    this.times = []; // arrival times of recent results, for the measured FPS
    this.frozen = null; // the captured still while the picture is frozen
    addEventListener("resize", () => this.frozen && this.draw());
  }

  async start() {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: 640, height: 480 },
    });
    this.video.srcObject = stream;
    await this.video.play();
    this.connect();
  }

  setModel(id) {
    this.model = id;
    if (this.ws) this.connect(); // the camera is running: switch now
    if (this.frozen) this.recheck(); // the still shows the new model's answer
  }

  /** Stops the picture and checks the still once more. Resolves when the new result is on screen. */
  async freeze() {
    this.video.pause();
    const still = document.createElement("canvas");
    still.width = this.video.videoWidth;
    still.height = this.video.videoHeight;
    still.getContext("2d").drawImage(this.video, 0, 0);
    this.frozen = still;
    this.draw(); // the last live boxes, until the check is done
    await this.check();
  }

  /** Runs the model on the still, which is sent in better quality than the live frames. */
  async check() {
    const still = this.frozen, model = this.model;
    const jpeg = await new Promise((done) => still.toBlob(done, "image/jpeg", 0.95));
    const body = new FormData();
    body.append("file", jpeg, "capture.jpg");
    const url = new URL("../api/detect", import.meta.url);
    if (model) url.searchParams.set("model", model);
    const res = await fetch(url, { method: "POST", body });
    if (!res.ok) throw new Error(`server answered ${res.status}`);
    const { detections } = await res.json();
    if (this.frozen !== still || this.model !== model) return; // back to live or another model since then
    this.last = detections;
    this.draw();
    this.onDetections(detections);
  }

  async unfreeze() {
    this.frozen = null;
    this.last = [];
    this.times = [];
    this.draw();
    this.onDetections([]); // the game must not count the frozen time as "held steady"
    await this.video.play();
  }

  /** The still with its boxes, as a JPEG. It is made in the browser; the server stores nothing. */
  picture() {
    const c = document.createElement("canvas");
    c.width = this.frozen.width;
    c.height = this.frozen.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(this.frozen, 0, 0);
    drawBoxes(ctx, this.last, c.width, c.height);
    return new Promise((done) => c.toBlob(done, "image/jpeg", 0.95));
  }

  connect() {
    clearInterval(this.timer);
    this.ws?.close();
    this.pending = 0;
    this.times = [];
    // Relative to this file, so the app also works under a path such as /waste/.
    const url = new URL("../ws/detect", import.meta.url);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    if (this.model) url.searchParams.set("model", this.model);
    this.ws = new WebSocket(url);
    this.ws.onmessage = (e) => {
      this.pending--;
      if (this.frozen) return; // a late answer for a live frame
      const msg = JSON.parse(e.data);
      this.last = msg.detections;
      this.ms = msg.ms;
      const now = performance.now();
      this.times = this.times.filter((t) => now - t < 2000);
      this.times.push(now);
      this.draw();
      this.onDetections(this.last);
    };
    this.ws.onopen = () => (this.timer = setInterval(() => this.sendFrame(), this.interval));
  }

  stop() {
    clearInterval(this.timer);
    this.ws?.close();
    this.video.srcObject?.getTracks().forEach((t) => t.stop());
  }

  sendFrame() {
    if (this.frozen || this.pending >= MAX_PENDING || this.ws.readyState !== 1 || !this.video.videoWidth) return;
    this.pending++; // capped, so frames can't pile up
    this.capture.width = this.video.videoWidth;
    this.capture.height = this.video.videoHeight;
    this.capture.getContext("2d").drawImage(this.video, 0, 0);
    const ws = this.ws; // the model may be switched before the JPEG is ready
    this.capture.toBlob((b) => b && ws.readyState === 1 && ws.send(b), "image/jpeg", 0.7);
  }

  draw() {
    const c = this.overlay;
    c.width = this.video.clientWidth;
    c.height = this.video.clientHeight;
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.font = "bold 14px system-ui";
    if (!this.frozen && this.times.length > 1) {
      const span = this.times[this.times.length - 1] - this.times[0];
      const text = `${(((this.times.length - 1) * 1000) / span).toFixed(1)} FPS · model ${this.ms} ms`;
      ctx.fillStyle = "rgba(0,0,0,.6)";
      ctx.fillRect(6, 6, ctx.measureText(text).width + 12, 22);
      ctx.fillStyle = "#fff";
      ctx.fillText(text, 12, 22);
    }
    drawBoxes(ctx, this.last, c.width, c.height);
  }
}

function drawBoxes(ctx, detections, w, h) {
  ctx.lineWidth = 3;
  ctx.font = "bold 14px system-ui";
  for (const d of detections) {
    const [x1, y1, x2, y2] = d.box;
    const x = x1 * w, y = y1 * h;
    ctx.strokeStyle = d.bin.color;
    ctx.strokeRect(x, y, (x2 - x1) * w, (y2 - y1) * h);
    const text = `${d.label} ${(d.confidence * 100) | 0}%`;
    const top = Math.max(y - 20, 0); // keeps the label inside the picture
    ctx.fillStyle = d.bin.color;
    ctx.fillRect(x, top, ctx.measureText(text).width + 10, 20);
    ctx.fillStyle = d.bin.text;
    ctx.fillText(text, x + 5, top + 15);
  }
}

// Capture / Save picture / Back to live. Call show() once the camera runs.
export function captureControls(box, client) {
  const button = (text, onclick) => Object.assign(document.createElement("button"), { type: "button", textContent: text, onclick });
  const status = Object.assign(document.createElement("span"), { role: "status" });
  let latest = 0; // only the newest check may change the message and the Save button
  const run = async (check, old) => {
    const mine = ++latest;
    let text;
    save.disabled = true;
    status.textContent = "Checking the picture…";
    try {
      await check();
      text = client.last.length ? "Checked again on the still picture." : "Nothing found in this picture.";
    } catch (e) {
      text = `Could not check again (${e.message}). These are the ${old} results.`;
    }
    if (mine !== latest) return; // back to live, or a newer check has started
    status.textContent = text;
    save.disabled = false;
  };
  client.recheck = () => run(() => client.check(), "previous");
  const capture = button("📸 Capture", () => {
    live(false);
    run(() => client.freeze(), "live");
  });
  const save = button("💾 Save picture", async () => {
    const name = client.last[0]?.waste_class ?? "nothing";
    const time = new Date().toLocaleString("sv").replace(/[ :]/g, "-"); // 2026-12-29-18-20-05
    const url = URL.createObjectURL(await client.picture());
    Object.assign(document.createElement("a"), { href: url, download: `waste-${name}-${time}.jpg` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  });
  const back = button("▶ Back to live", () => {
    latest++;
    live(true);
    client.unfreeze();
  });
  const live = (on) => {
    capture.hidden = !on;
    save.hidden = back.hidden = on;
    status.textContent = "";
  };
  live(true);
  box.replaceChildren(capture, save, back, status);
  return { show: () => (box.hidden = false) };
}

// Fills a <select> with the models the server offers. It stays hidden if there is only one.
export async function modelMenu(select, client) {
  const { default: first, models } = await (await fetch(new URL("../api/models", import.meta.url))).json();
  if (models.length < 2) return;
  select.replaceChildren(...models.map((m) => new Option(m.name, m.id, false, m.id === first)));
  select.onchange = () => client.setModel(select.value);
  select.hidden = false;
}
