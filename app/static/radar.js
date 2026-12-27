// Bản đồ nhìn từ trên xuống. Cạnh dưới luôn là phía máy quay, một mét ngang bằng một mét dọc.
const C = { bg: "#0E1116", seen: "#1A212B", grid: "#2A313C", text: "#E6EDF3", soft: "#9BA7B4", blue: "#3B82F6",
  yellow: "#FACC15", red: "#EF4444", green: "#22C55E", gray: "#6B7280" };
const STALE_MS = 1000, MAX_GUESS_S = 0.25, SHRINK_MS = 4000;
const VIEWS = [6, 9, 14, 20, 30, 50, 80, 120];  // mét, bề cao vùng đang xem
const calm = matchMedia("(prefers-reduced-motion: reduce)");

export class Radar {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.data = null;
    this.receivedAt = 0;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    const loop = () => { this.draw(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  update(data) { this.data = data; this.receivedAt = performance.now(); }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas.parentElement, ratio = devicePixelRatio;
    this.w = w; this.h = h;
    this.canvas.width = Math.round(w * ratio);
    this.canvas.height = Math.round(h * ratio);
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  // Mét → pixel. Hình chữ nhật căn sàn có thể đặt chéo so với máy, nên xoay cho hướng nhìn của máy quay lên trên.
  fit(floor, objects) {
    const pts = floor.polygon, half = pts.length / 2;
    const mean = list => list.reduce((s, p) => [s[0] + p[0] / list.length, s[1] + p[1] / list.length], [0, 0]);
    const near = mean(pts.slice(0, half)), far = mean(pts.slice(half));
    const angle = Math.atan2(far[0] - near[0], far[1] - near[1]), cos = Math.cos(angle), sin = Math.sin(angle);
    const turn = ([x, y]) => [x * cos - y * sin, x * sin + y * cos];
    const [middle] = turn(near), seen = pts.map(turn), bottom = Math.min(...seen.map(p => p[1]));
    const reach = list => Math.max(0, ...list.map(([x, y]) => Math.max(y - bottom, 2 * Math.abs(x - middle))));

    // Máy thấy tới vài chục mét nhưng người thường chỉ ở vài mét đầu, nên phóng to vừa đủ chỗ có đối tượng.
    // Phóng ra thì làm ngay, thu vào thì đợi vài giây cho hình khỏi giật.
    const all = reach(seen), need = reach([...objects.map(o => turn([o.x, o.y])), ...rectOf(floor).map(turn)]) + 1;
    const want = Math.min(VIEWS.find(v => v >= need) ?? Infinity, all), now = performance.now();
    if (!this.view || this.view > all || want >= this.view) { this.view = want; this.since = now; }
    else if (now - this.since > SHRINK_MS) this.view = want;
    if (VIEWS.find(v => v >= need) >= this.view) this.since = now;

    const pad = { side: 30, top: 24, bottom: 40 };
    this.scale = Math.min((this.w - 2 * pad.side) / this.view, (this.h - pad.top - pad.bottom) / this.view);
    const cx = this.w / 2 - middle * this.scale, cy = this.h - pad.bottom + bottom * this.scale;
    this.at = (x, y) => { const [u, v] = turn([x, y]); return [cx + u * this.scale, cy - v * this.scale]; };
    this.back = (px, py) => {
      const u = (px - cx) / this.scale, v = (cy - py) / this.scale;
      return [u * cos + v * sin, -u * sin + v * cos];
    };
  }

  draw() {
    const { ctx, data } = this;
    if (!this.w) return;
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, this.w, this.h);
    const floor = data?.floor;
    if (!floor?.polygon.length) {
      this.message(floor ? "Góc máy này chưa đủ chính xác để đo. Hãy căn chỉnh mặt sàn." : "Chưa có nguồn hình");
      return;
    }
    this.fit(floor, data.objects);
    this.floor(floor);
    const age = performance.now() - this.receivedAt;
    const ahead = data.source.state === "live" ? Math.min(age / 1000, MAX_GUESS_S) : 0;
    const objects = [...data.objects].sort((a, b) => a.risk - b.risk);
    for (const o of objects) this.path(o, ahead);
    for (const o of objects) this.body(o, ahead, data.pairs);
    for (const p of data.pairs) this.collision(p);
    if (age > STALE_MS) this.message("Mất dữ liệu", true);
    else if (data.source.state === "reconnecting") this.message("Mất tín hiệu", true);
  }

  floor(floor) {
    const { ctx } = this;
    ctx.fillStyle = C.seen;
    this.line(floor.polygon, true);
    ctx.fill();
    const step = this.view > 100 ? 20 : this.view > 20 ? 5 : 1;
    const corners = [[0, 0], [this.w, 0], [this.w, this.h], [0, this.h]].map(p => this.back(...p));
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.lineWidth = 1;
    for (const axis of [0, 1]) {
      const all = corners.map(c => c[axis]), other = corners.map(c => c[1 - axis]);
      const from = Math.min(...other), to = Math.max(...other);
      for (let k = Math.ceil(Math.min(...all) / step); k * step <= Math.max(...all); k++) {
        const ends = axis ? [[from, k * step], [to, k * step]] : [[k * step, from], [k * step, to]];
        const seg = clip(...this.at(...ends[0]), ...this.at(...ends[1]), this.w, this.h);
        if (!seg) continue;
        ctx.strokeStyle = C.grid;
        ctx.beginPath();
        ctx.moveTo(seg[0], seg[1]);
        ctx.lineTo(seg[2], seg[3]);
        ctx.stroke();
        // Số mét ghi ở đầu trái của đường ngang, đầu dưới của đường dọc.
        const flip = axis ? seg[0] > seg[2] : seg[1] < seg[3];
        const [x, y] = flip ? [seg[2], seg[3]] : [seg[0], seg[1]];
        const inside = axis ? y > 12 && y < this.h - 38 : x > 30 && x < this.w - 14;
        if (inside) this.text(`${k * step}`, x + (axis ? 5 : 0), axis ? y - 3 : this.h - 22, C.soft, axis ? "left" : "center");
      }
    }
    if (floor.rect) {
      ctx.setLineDash([6, 5]);
      ctx.strokeStyle = C.soft;
      ctx.lineWidth = 1.5;
      this.line(rectOf(floor), true);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    this.text(`▼ Phía máy quay · mỗi ô ${step} m`, this.w / 2, this.h - 6, C.soft, "center");
  }

  path(o, ahead) {
    const { ctx } = this, now = [o.x + o.vx * ahead, o.y + o.vy * ahead];
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.strokeStyle = C.blue;
    this.line([...o.trail, now]);
    ctx.stroke();
    if (!o.pred.length) return;
    const color = o.risk ? C.red : o.usable ? C.yellow : C.gray;
    const points = [now, ...o.pred.map(p => [p[1], p[2]])], left = [], right = [];
    points.forEach(([x, y], k) => {
      const a = points[Math.max(k - 1, 0)], b = points[Math.min(k + 1, points.length - 1)];
      const dx = b[0] - a[0], dy = b[1] - a[1], n = Math.hypot(dx, dy) || 1, s = k ? o.pred[k - 1][3] : 0;
      left.push([x - dy / n * s, y + dx / n * s]);
      right.unshift([x + dy / n * s, y - dx / n * s]);
    });
    ctx.globalAlpha = 0.22;
    ctx.fillStyle = color;
    this.line([...left, ...right], true);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    this.line(points);
    ctx.stroke();
  }

  body(o, ahead, pairs) {
    const { ctx } = this, [x, y] = this.at(o.x + o.vx * ahead, o.y + o.vy * ahead);
    const color = o.risk ? C.red : o.usable ? C.green : C.gray;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash(o.lost ? [4, 4] : []);
    ctx.beginPath();
    ctx.arc(x, y, o.r * this.scale, 0, 7);
    ctx.stroke();
    ctx.setLineDash([]);
    if (!o.still) this.arrow(x, y, ...this.at(o.x + o.vx * (ahead + 0.7), o.y + o.vy * (ahead + 0.7)));
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, 7);
    ctx.fill();
    ctx.font = "600 13px Segoe UI, sans-serif";
    // Tên nằm phía xa điểm va chạm, chừa chỗ cho tia chớp và số giây.
    const pair = pairs.find(p => p.a === o.id || p.b === o.id);
    const below = pair && y > this.at(pair.x, pair.y)[1];
    this.text(`${o.label} #${o.id}`, x, below ? y + 23 : y - 12, C.text, "center", true);
  }

  arrow(x0, y0, x1, y1) {
    const { ctx } = this, a = Math.atan2(y1 - y0, x1 - x0);
    if (Math.hypot(x1 - x0, y1 - y0) < 8) return;
    ctx.strokeStyle = C.text;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    for (const side of [2.6, -2.6]) {
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 + 9 * Math.cos(a + side), y1 + 9 * Math.sin(a + side));
    }
    ctx.stroke();
  }

  collision(p) {
    const { ctx } = this, [x, y] = this.at(p.x, p.y);
    const size = calm.matches ? 1 : 1 + 0.15 * Math.sin(performance.now() / 90);
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(size, size);
    ctx.beginPath();  // tia chớp
    [[4, -20], [-10, 3], [-1, 3], [-5, 20], [10, -5], [1, -5]].forEach(([u, v], k) => k ? ctx.lineTo(u, v) : ctx.moveTo(u, v));
    ctx.closePath();
    ctx.fillStyle = C.red;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
    ctx.restore();
    ctx.font = "700 20px Segoe UI, sans-serif";
    this.text(`${p.ttc.toFixed(1)}s`, x + 16, y + 7, "#FCA5A5", "left", true);
  }

  line(points, close = false) {
    this.ctx.beginPath();
    points.forEach((p, k) => this.ctx[k ? "lineTo" : "moveTo"](...this.at(...p)));
    if (close) this.ctx.closePath();
  }

  text(text, x, y, color, align, outline = false) {
    const { ctx } = this;
    ctx.textAlign = align;
    const half = ctx.measureText(text).width / 2 + 4;
    if (align === "center") x = Math.min(Math.max(x, half), this.w - half);
    if (outline) {
      ctx.strokeStyle = C.bg;
      ctx.lineWidth = 4;
      ctx.strokeText(text, x, y);
    }
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  }

  message(text, dim = false) {
    const { ctx } = this;
    if (dim) {
      ctx.fillStyle = "rgb(14 17 22 / .75)";
      ctx.fillRect(0, 0, this.w, this.h);
    }
    ctx.font = "16px Segoe UI, sans-serif";
    this.text(text, this.w / 2, this.h / 2, dim ? "#FCA5A5" : C.soft, "center");
  }
}

function rectOf(floor) {
  const [w, d] = floor.rect ?? [];
  return floor.rect ? [[0, 0], [w, 0], [w, d], [0, d]] : [];
}

// Phần của đoạn thẳng nằm trong khung (0, 0, w, h), hoặc null (Liang–Barsky).
function clip(x0, y0, x1, y1, w, h) {
  const dx = x1 - x0, dy = y1 - y0;
  let a = 0, b = 1;
  for (const [p, q] of [[-dx, x0], [dx, w - x0], [-dy, y0], [dy, h - y0]]) {
    if (Math.abs(p) < 1e-9) { if (q < 0) return null; continue; }
    if (p < 0) a = Math.max(a, q / p); else b = Math.min(b, q / p);
  }
  return a > b ? null : [x0 + a * dx, y0 + a * dy, x0 + b * dx, y0 + b * dy];
}
