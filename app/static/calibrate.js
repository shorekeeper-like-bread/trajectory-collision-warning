// Căn mặt sàn: hình đứng yên, bấm 4 góc, server vẽ thử lưới sàn và ước tính sai số trước khi lưu.
const $ = id => document.getElementById(id);
const GRAB_PX = 16, LOUPE = 150, ZOOM = 4;
const QUALITY = { good: "tốt", fair: "tạm được", poor: "kém, nên chọn hình chữ nhật lớn hơn" };

export class Calibration {
  constructor(api) {
    this.api = api;
    this.dialog = $("calibration");
    this.canvas = $("floor-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.asked = 0;
    this.canvas.onpointerdown = e => this.press(e);
    this.canvas.onpointermove = e => this.move(e);
    this.canvas.onpointerup = () => { if (this.dragging) { this.dragging = false; this.check(); } };
    this.canvas.onpointerleave = () => { this.mouse = null; this.draw(); };
    this.canvas.onkeydown = e => this.nudge(e);
    $("width_m").oninput = $("depth_m").oninput = () => this.check();
    $("undo-point").onclick = () => { this.points.pop(); this.selected = this.points.length - 1; this.check(); };
    $("cancel-calibration").onclick = () => this.dialog.close();
    $("calibration-form").onsubmit = e => { e.preventDefault(); this.save(); };
    this.dialog.onclose = () => { this.asked++; URL.revokeObjectURL(this.image.src); };
    new ResizeObserver(() => this.resize()).observe(this.canvas.parentElement);
  }

  async open() {
    const image = new Image();
    image.src = URL.createObjectURL(await (await this.api("GET", "/api/snapshot")).blob());
    await image.decode();
    this.image = image;
    this.points = [];
    this.selected = -1;
    this.preview = this.mouse = null;
    this.dialog.showModal();
    this.canvas.focus();
    this.resize();
    this.check();
  }

  resize() {
    if (!this.image || !this.dialog.open) return;
    const box = this.canvas.parentElement, { naturalWidth: w, naturalHeight: h } = this.image;
    const scale = Math.min(box.clientWidth / w, box.clientHeight / h);
    this.canvas.style.width = `${w * scale}px`;
    this.canvas.style.height = `${h * scale}px`;
    this.canvas.width = Math.round(w * scale * devicePixelRatio);
    this.canvas.height = Math.round(h * scale * devicePixelRatio);
    this.draw();
  }

  // Vị trí chuột → pixel gốc của khung hình.
  locate(e) {
    const r = this.canvas.getBoundingClientRect(), { naturalWidth: w, naturalHeight: h } = this.image;
    const keep = (v, max) => Math.min(Math.max(v, 0), max);
    return [keep((e.clientX - r.left) / r.width * w, w), keep((e.clientY - r.top) / r.height * h, h)];
  }

  press(e) {
    this.canvas.setPointerCapture(e.pointerId);
    this.mouse = this.locate(e);
    const reach = GRAB_PX * this.image.naturalWidth / this.canvas.clientWidth;
    const near = this.points.findIndex(p => Math.hypot(p[0] - this.mouse[0], p[1] - this.mouse[1]) < reach);
    if (near >= 0) this.selected = near;
    else if (this.points.length < 4) this.selected = this.points.push(this.mouse) - 1;
    else return;
    this.dragging = true;
    this.draw();
  }

  move(e) {
    this.mouse = this.locate(e);
    if (this.dragging) { this.points[this.selected] = this.mouse; this.preview = null; }
    this.draw();
  }

  nudge(e) {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!step || this.selected < 0) return;
    e.preventDefault();
    const p = this.points[this.selected];
    this.mouse = this.points[this.selected] = [p[0] + step[0], p[1] + step[1]];
    this.check();
  }

  body() {
    return { points: this.points, width_m: $("width_m").valueAsNumber, depth_m: $("depth_m").valueAsNumber,
      frame_w: this.image.naturalWidth, frame_h: this.image.naturalHeight };
  }

  async check() {
    const asked = ++this.asked, left = 4 - this.points.length, result = $("calibration-result");
    this.preview = null;
    $("save-calibration").disabled = true;
    $("undo-point").disabled = !this.points.length;
    result.textContent = result.className = "";
    $("calibration-step").textContent = left
      ? `Bấm vào 4 góc của một hình chữ nhật trên sàn, nên từ 2 × 2 m trở lên. Còn ${left} góc.`
      : "Kéo góc hoặc dùng phím mũi tên để chỉnh. Lưới xanh trùng với vân gạch là đúng.";
    this.draw();
    if (left) return;
    if (!$("calibration-form").checkValidity()) {
      result.textContent = "Nhập số mét Rộng và Dài, từ 0,2 đến 200.";
      return;
    }
    await new Promise(done => setTimeout(done, 120));  // đang gõ số hoặc giữ phím thì đợi dừng tay rồi mới hỏi server
    if (asked !== this.asked) return;
    try {
      const preview = await (await this.api("POST", "/api/calibration?dry_run=1", this.body())).json();
      if (asked !== this.asked) return;
      this.preview = preview;
      const error = preview.error_m < 1 ? `${Math.round(preview.error_m * 100)} cm`
        : preview.error_m < 20 ? `${preview.error_m.toFixed(1).replace(".", ",")} m` : "hơn 20 m";
      result.textContent = `Sai số ước tính ở xa: ±${error} (${QUALITY[preview.quality]})`;
      result.className = preview.quality;
      $("save-calibration").disabled = false;
      this.draw();
    } catch (e) {
      if (asked !== this.asked) return;
      result.textContent = e.message;
      result.className = "poor";
    }
  }

  async save() {
    if ($("save-calibration").disabled) return;
    try {
      await this.api("POST", "/api/calibration", this.body());
      this.dialog.close();
    } catch (e) {
      $("calibration-result").textContent = e.message;
      $("calibration-result").className = "poor";
    }
  }

  draw() {
    const { ctx, canvas, image, preview } = this;
    if (!image) return;
    const k = canvas.width / image.naturalWidth, px = devicePixelRatio / k;  // px: một pixel màn hình tính theo ảnh gốc
    ctx.setTransform(k, 0, 0, k, 0, 0);
    ctx.drawImage(image, 0, 0);
    if (preview) {
      ctx.strokeStyle = "rgb(56 189 248 / .8)";
      ctx.lineWidth = 1.5 * px;
      ctx.beginPath();
      for (const [x0, y0, x1, y1] of preview.grid) { ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); }
      ctx.stroke();
    }
    const shape = preview?.corners ?? this.points;
    ctx.strokeStyle = "#FACC15";
    ctx.lineWidth = 3 * px;
    ctx.beginPath();
    shape.forEach((p, n) => n ? ctx.lineTo(...p) : ctx.moveTo(...p));
    if (preview) ctx.closePath();
    ctx.stroke();
    this.points.forEach((p, n) => {
      ctx.fillStyle = n === this.selected ? "#EF4444" : "#FACC15";
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 1.5 * px;
      ctx.beginPath();
      ctx.arc(...p, 6 * px, 0, 7);
      ctx.fill();
      ctx.stroke();
    });
    if (preview) {
      const [a, b, c] = preview.corners;
      this.label("Rộng", (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, px);
      this.label("Dài", (b[0] + c[0]) / 2, (b[1] + c[1]) / 2, px);
    }
    if (this.mouse && (this.points.length < 4 || this.dragging)) this.loupe(px);
  }

  label(text, x, y, px) {
    const { ctx } = this;
    ctx.font = `600 ${16 * px}px Segoe UI, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const w = ctx.measureText(text).width + 14 * px;
    ctx.fillStyle = "#0E1116";
    ctx.fillRect(x - w / 2, y - 13 * px, w, 26 * px);
    ctx.fillStyle = "#FACC15";
    ctx.fillText(text, x, y);
  }

  // Kính lúp nằm lệch khỏi con trỏ, đổi bên khi gần mép.
  loupe(px) {
    const { ctx, image } = this, [u, v] = this.mouse, size = LOUPE * px, source = size / ZOOM;
    const x = u + size + 24 * px > image.naturalWidth ? u - size - 24 * px : u + 24 * px;
    const y = v - size - 24 * px < 0 ? v + 24 * px : v - size - 24 * px;
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, size, size);
    ctx.fillStyle = "#000";
    ctx.fill();
    ctx.clip();
    ctx.drawImage(image, u - source / 2, v - source / 2, source, source, x, y, size, size);
    ctx.strokeStyle = "#EF4444";
    ctx.lineWidth = px;
    ctx.beginPath();
    ctx.moveTo(x + size / 2, y); ctx.lineTo(x + size / 2, y + size);
    ctx.moveTo(x, y + size / 2); ctx.lineTo(x + size, y + size / 2);
    ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = "#FACC15";
    ctx.lineWidth = 2 * px;
    ctx.strokeRect(x, y, size, size);
  }
}
