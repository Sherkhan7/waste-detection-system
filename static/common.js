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
    if (this.pending >= MAX_PENDING || this.ws.readyState !== 1 || !this.video.videoWidth) return;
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
    ctx.lineWidth = 3;
    ctx.font = "bold 14px system-ui";
    if (this.times.length > 1) {
      const span = this.times[this.times.length - 1] - this.times[0];
      const text = `${(((this.times.length - 1) * 1000) / span).toFixed(1)} FPS · model ${this.ms} ms`;
      ctx.fillStyle = "rgba(0,0,0,.6)";
      ctx.fillRect(6, 6, ctx.measureText(text).width + 12, 22);
      ctx.fillStyle = "#fff";
      ctx.fillText(text, 12, 22);
    }
    for (const d of this.last) {
      const [x1, y1, x2, y2] = d.box;
      const x = x1 * c.width, y = y1 * c.height;
      ctx.strokeStyle = d.bin.color;
      ctx.strokeRect(x, y, (x2 - x1) * c.width, (y2 - y1) * c.height);
      const text = `${d.label} ${(d.confidence * 100) | 0}%`;
      ctx.fillStyle = d.bin.color;
      ctx.fillRect(x, y - 20, ctx.measureText(text).width + 10, 20);
      ctx.fillStyle = d.bin.text;
      ctx.fillText(text, x + 5, y - 5);
    }
  }
}

// Fills a <select> with the models the server offers. It stays hidden if there is only one.
export async function modelMenu(select, client) {
  const { default: first, models } = await (await fetch(new URL("../api/models", import.meta.url))).json();
  if (models.length < 2) return;
  select.replaceChildren(...models.map((m) => new Option(m.name, m.id, false, m.id === first)));
  select.onchange = () => client.setModel(select.value);
  select.hidden = false;
}
