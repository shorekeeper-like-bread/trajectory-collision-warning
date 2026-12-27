import { Calibration } from "./calibrate.js";
import { Radar } from "./radar.js";
import { Siren } from "./siren.js";

const $ = id => document.getElementById(id);
const number = (v, digits) => v.toLocaleString("vi-VN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const SLIDERS = ["sharpen_level", "horizon_s", "d_safe_m", "t_warn_s", "quick_h_m", "quick_pitch_deg"];
const STATES = { none: "Chưa có nguồn hình", connecting: "Đang kết nối…", live: "Đang chạy", reconnecting: "Mất tín hiệu, đang nối lại…",
  paused: "Đang tạm dừng", ended: "Đã phát hết video", error: "Nguồn hình bị lỗi" };
const LOST = "Mất liên lạc với phần mềm. Kiểm tra cửa sổ run.bat còn mở không.";

const radar = new Radar($("radar"));
const siren = new Siren();
let socket, settings, data = null, kind = null, lastEvent = null, savingClips = false, editing = 0;

// --- Gọi server ----------------------------------------------------------------------------------------------------

async function api(method, path, body) {
  let reply;
  try {
    const raw = body instanceof Blob;
    reply = await fetch(path, { method, body: raw ? body : body && JSON.stringify(body),
      headers: body && !raw ? { "Content-Type": "application/json" } : {} });
  } catch {
    throw new Error(LOST);
  }
  if (!reply.ok) {
    const detail = (await reply.json().catch(() => ({}))).detail;
    throw new Error(typeof detail === "string" ? detail : "Phần mềm không nhận giá trị này. Kiểm tra lại số vừa nhập.");
  }
  return reply;
}

// Chạy việc của một nút: khoá nút trong lúc đợi, lỗi thì hiện lên đầu trang.
async function run(button, work) {
  if (button) button.disabled = true;
  $("error").hidden = true;
  try {
    await work();
  } catch (e) {
    $("error-text").textContent = e.message;
    $("error").hidden = false;
  } finally {
    if (button) button.disabled = false;
  }
}
const onClick = (id, work) => { $(id).onclick = e => run(e.currentTarget, work); };
$("error-close").onclick = () => { $("error").hidden = true; };

// --- Dữ liệu trực tiếp ----------------------------------------------------------------------------------------------

function connect() {
  socket = new WebSocket(`ws://${location.host}/ws/telemetry`);
  socket.onopen = () => { $("video").src = `/api/video_feed?${Date.now()}`; };
  socket.onmessage = e => show(JSON.parse(e.data));
  socket.onclose = () => {
    setStatus("bad", LOST);
    siren.release();
    setTimeout(connect, 1000);
  };
}

function setStatus(dot, text) {
  $("dot").className = `dot ${dot}`;
  setText("status-text", text);
}

// Chỉ đụng vào trang khi chữ thật sự đổi, vì hàm này chạy 30 lần mỗi giây.
function setText(id, text) {
  if ($(id).textContent !== text) $(id).textContent = text;
}

function show(next) {
  const first = !data;
  data = next;
  radar.update(data);
  const { source, perf, floor, alarm, pairs } = data, { state } = source, running = state !== "none";

  const speed = state === "live" && perf.fps ? ` · ${number(perf.fps, 0)} khung/giây` : "";
  const device = perf.device ? ` · ${perf.device}` : "";
  setStatus({ live: "live", none: "", error: "bad", reconnecting: "bad" }[state] ?? "wait", STATES[state] + speed + device);

  $("empty").hidden = running;
  $("video").hidden = !floor;
  $("waiting").hidden = !running || !!floor;
  setText("waiting", state === "connecting" || state === "live" ? "Đang kết nối tới nguồn hình…" : STATES[state]);
  $("now").hidden = !running;
  setText("source-name", source.name);
  $("pause").hidden = source.live;
  setText("pause", state === "paused" ? "Chạy tiếp" : state === "ended" ? "Phát lại" : "Tạm dừng");
  $("loop-label").hidden = source.loop === null;
  $("loop").checked = !!source.loop;

  $("calibrate").disabled = $("mode").disabled = !floor;
  const quick = data.mode === "quick";
  $("approx").hidden = !quick;
  setText("mode", quick ? "Dùng lại mặt sàn đã căn" : "Chế độ Test Nhanh");
  setText("floor", !floor ? "Chọn nguồn hình trước." : quick
    ? `Test Nhanh: số mét ước chừng, coi như máy cao ${number(floor.cam.h, 1)} m, chúi ${number(floor.cam.pitch, 0)}°.`
    : `Đã căn theo hình ${number(floor.rect[0], 1)} × ${number(floor.rect[1], 1)} m.`);
  if (quick && settings.quick_auto) {
    setSlider("quick_h_m", floor.cam.h);
    setSlider("quick_pitch_deg", floor.cam.pitch);
  }

  $("alarm").hidden = !alarm.active;
  if (alarm.active) {
    const worst = pairs.reduce((a, b) => a.ttc < b.ttc ? a : b);
    const name = id => { const o = data.objects.find(o => o.id === id); return o ? `${o.label} #${id}` : `#${id}`; };
    setText("alarm-who", `VA CHẠM: ${name(worst.a)} và ${name(worst.b)}`);
    setText("alarm-ttc", `sau ${worst.ttc.toFixed(1)}s`);
  } else {
    setText("alarm-who", "");
  }
  if (alarm.event_id !== lastEvent) {
    lastEvent = alarm.event_id;
    if (alarm.active && settings.siren_on) {
      siren.play();
      if (siren.playing) socket.send(alarm.event_id);  // không có tin này thì máy tự kêu còi dự phòng
    }
    if (!first) loadAlerts();
  }
  if (!alarm.active) siren.release();
  showSiren();

  const notices = JSON.stringify(data.notices);
  if (notices !== show.notices) {
    show.notices = notices;
    $("notices").replaceChildren(...data.notices.map(n => element("p", n.text, "bar note")));
  }
}

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

// --- Còi -----------------------------------------------------------------------------------------------------------

function showSiren() {
  $("unlock").hidden = !(settings.siren_on && siren.blocked);
  setText("siren-status", !settings.siren_on ? "Còi: Tắt" : siren.blocked ? "Còi: Bị chặn" : "Còi: Bật");
}
siren.context.onstatechange = () => settings && showSiren();
for (const type of ["pointerdown", "keydown"]) addEventListener(type, () => { if (siren.blocked) siren.unlock(); }, true);

// --- Nguồn hình ----------------------------------------------------------------------------------------------------

function pickKind(next) {
  kind = next;
  document.querySelectorAll(".kinds button").forEach(b => b.setAttribute("aria-pressed", b.dataset.kind === kind));
  document.querySelectorAll("[data-panel]").forEach(p => { p.hidden = p.dataset.panel !== kind; });
}

document.querySelectorAll("button[data-kind]").forEach(button => {
  button.onclick = () => run(button, async () => {
    pickKind(button.dataset.kind);
    if (kind === "url") $("url").focus();
    if (kind === "usb") await scan();
    if (kind === "file") await loadVideos();
    if (kind === "sim") await api("POST", "/api/source", { kind: "sim" });
  });
});

document.querySelector("form[data-panel=url]").onsubmit = e => {
  e.preventDefault();
  run(e.submitter, async () => {
    const value = $("url").value.trim();
    await api("POST", "/api/source", { kind: "url", value });
    if (!/[@?]/.test(value)) localStorage.cameraUrl = value;  // link có mật khẩu thì không lưu lại
  });
};
$("url").value = localStorage.cameraUrl ?? "";

async function scan() {
  $("cameras").replaceChildren(element("p", "Đang dò, mất vài giây…", "hint"));
  const found = await (await api("GET", "/api/cameras")).json().catch(() => []);
  $("cameras").replaceChildren(...found.length ? found.map(camera => {
    const text = `Camera ${camera.index} · ${camera.in_use ? "đang dùng" : `${camera.width}×${camera.height}`}`;
    const button = element("button", text);
    button.disabled = camera.in_use;
    button.onclick = () => run(button, () => api("POST", "/api/source", { kind: "usb", value: camera.index }));
    return button;
  }) : [element("p", "Không thấy camera nào. Cắm lại cáp, tắt Zoom hoặc Zalo rồi quét lại.", "hint")]);
}
onClick("scan", scan);

async function loadVideos(choose) {
  const list = await (await api("GET", "/api/videos")).json();
  $("videos").replaceChildren(...list.map(v => new Option(`${v.name} (${number(v.size_mb, 1)} MB)`, v.name)));
  if (!list.length) $("videos").append(new Option("Chưa có video, hãy bấm Thêm video", ""));
  if (choose) $("videos").value = choose;
  $("play").disabled = !list.length;
}
$("play").onclick = () => run(null, () => api("POST", "/api/source", { kind: "file", value: $("videos").value }));
$("add-video").onclick = () => $("video-file").click();
$("video-file").onchange = () => run($("add-video"), async () => {
  const [file] = $("video-file").files;
  $("video-file").value = "";
  if (!file) return;
  setText("add-video", "Đang chép…");
  try {
    const { name } = await (await api("PUT", `/api/videos/${encodeURIComponent(file.name)}`, file)).json();
    await loadVideos(name);
  } finally {
    setText("add-video", "Thêm video");
  }
});
onClick("stop", () => api("POST", "/api/source/stop"));
onClick("pause", () => api("POST", "/api/playback", { paused: data.source.state === "live" }));
$("loop").onchange = () => run(null, () => api("POST", "/api/playback", { loop: $("loop").checked }));

// --- Mặt sàn -------------------------------------------------------------------------------------------------------

const calibration = new Calibration(api);
$("calibrate").onclick = () => run(null, () => calibration.open());
$("mode").onclick = () => run(null, () => api("POST", "/api/mode", { mode: data.mode === "quick" ? "metric" : "quick" }));
document.querySelectorAll(".presets button").forEach(b => {
  b.onclick = () => run(null, () => saveSettings({ quick_auto: false, quick_h_m: +b.dataset.h, quick_pitch_deg: +b.dataset.pitch }));
});

// --- Cài đặt -------------------------------------------------------------------------------------------------------

function setSlider(id, value) {
  const slider = $(id);
  if (document.activeElement === slider && editing) return;  // đừng giật thanh trượt khỏi tay người đang kéo
  slider.value = value;
  label(slider);
}

function label(slider) {
  const digits = slider.step === "1" ? 0 : 1, unit = slider.dataset.unit;
  const text = number(+slider.value, digits) + (unit === "°" ? unit : ` ${unit}`);
  const output = document.querySelector(`output[for=${slider.id}]`);
  if (output.textContent !== text) output.textContent = text;
  slider.setAttribute("aria-valuetext", text);
}

function showSettings(next) {
  settings = next;
  SLIDERS.forEach(id => setSlider(id, settings[id]));
  $("quick_auto").checked = settings.quick_auto;
  $("siren_on").checked = settings.siren_on;
  $("sharpen_on").checked = settings.sharpen_on;
  $("sharpen_level").disabled = !settings.sharpen_on;
  document.querySelectorAll("#groups input").forEach(box => { box.checked = settings.groups.includes(box.value); });
  showSiren();
}

async function saveSettings(patch) {
  showSettings(await (await api("PUT", "/api/settings", patch)).json());
}

SLIDERS.forEach(id => {
  $(id).oninput = () => {
    label($(id));
    clearTimeout(editing);
    editing = setTimeout(() => {
      editing = 0;
      run(null, () => saveSettings({ [id]: +$(id).value, ...id.startsWith("quick") ? { quick_auto: false } : {} }));
    }, 150);
  };
});
for (const id of ["siren_on", "sharpen_on", "quick_auto"]) {
  $(id).onchange = () => run(null, async () => {
    await saveSettings({ [id]: $(id).checked });
    if (!settings.siren_on) siren.stop();
  });
}
onClick("reset", async () => showSettings(await (await api("POST", "/api/settings/reset")).json()));

// --- Nhật ký -------------------------------------------------------------------------------------------------------

async function loadAlerts() {
  const { items, total, size_mb } = await (await api("GET", "/api/alerts")).json().catch(() => ({ items: [], total: 0, size_mb: 0 }));
  $("no-alerts").hidden = items.length > 0;
  setText("log-size", total ? `${total} lần · clip chiếm ${number(size_mb, 1)} MB` : "");
  $("alerts").replaceChildren(...items.map(row));
  savingClips = items.some(a => a.clip_status === "saving");
}

function row(alert) {
  const tr = document.createElement("tr"), time = new Date(alert.time), about = alert.mode === "quick" ? "≈ " : "";
  const cells = [time.toLocaleString("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit", day: "2-digit", month: "2-digit" }),
    `${alert.a} và ${alert.b}`, `${number(alert.ttc, 1)} giây`, `${about}${number(alert.dcpa, 2)} m`,
    alert.mode === "quick" ? "Test Nhanh" : "Đã căn sàn", alert.source];
  tr.append(...cells.map(text => element("td", text)));
  const last = element("td", { saving: "Đang lưu…", none: "Không lưu", missing: "Đã mất" }[alert.clip_status] ?? "");
  if (alert.clip_status === "ready") {
    const button = element("button", "Xem");
    button.setAttribute("aria-label", `Xem clip ${cells[1]} lúc ${cells[0]}`);
    last.append(button);
    tr.className = "playable";
    tr.onclick = () => openClip(alert, cells[0]);
  }
  tr.append(last);
  return tr;
}

function openClip(alert, time) {
  $("clip-title").textContent = `${alert.a} và ${alert.b}, ${time}`;
  $("clip-video").src = `/api/alerts/${encodeURIComponent(alert.id)}/clip`;
  $("clip").showModal();
  $("clip-video").play().catch(() => {});  // trình duyệt không cho tự phát thì người dùng bấm nút phát
}
$("clip").onclose = () => { $("clip-video").removeAttribute("src"); $("clip-video").load(); };
onClick("open-folder", () => api("POST", "/api/alerts/open-folder"));
setInterval(() => { if (savingClips) loadAlerts().catch(() => {}); }, 1500);

// --- Khởi động -----------------------------------------------------------------------------------------------------

async function start() {
  let state;
  try {
    state = await (await api("GET", "/api/state")).json();
  } catch (e) {
    setStatus("bad", e.message);
    setTimeout(start, 1000);
    return;
  }
  for (const id of SLIDERS) [$(id).min, $(id).max] = state.limits[id];
  $("groups").replaceChildren(...Object.entries(state.groups).map(([id, name]) => {
    const line = element("label", "", "check"), box = document.createElement("input");
    box.type = "checkbox";
    box.value = id;
    box.onchange = () => run(null, () => saveSettings({
      groups: [...document.querySelectorAll("#groups input:checked")].map(b => b.value) }));
    line.append(box, name);
    return line;
  }));
  showSettings(state.settings);
  await loadAlerts().catch(() => {});
  connect();
}
start();
