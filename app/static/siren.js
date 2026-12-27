// Còi hai tông bằng Web Audio, không cần file âm thanh.
const MAX_S = 3, MIN_S = 1;

export class Siren {
  constructor() {
    this.context = new AudioContext();
    this.playing = null;
  }

  // Trình duyệt chỉ cho phát tiếng sau khi người dùng đã bấm vào trang.
  get blocked() { return this.context.state !== "running"; }

  unlock() { return this.context.resume(); }

  play() {
    if (this.blocked || this.playing) return;
    const start = this.context.currentTime, tone = this.context.createOscillator(), volume = this.context.createGain();
    tone.type = "square";
    for (let k = 0; k < MAX_S * 4; k++) tone.frequency.setValueAtTime(k % 2 ? 660 : 880, start + k * 0.25);
    volume.gain.setValueAtTime(0, start);
    volume.gain.linearRampToValueAtTime(0.35, start + 0.02);
    tone.connect(volume).connect(this.context.destination);
    tone.start(start);
    tone.stop(start + MAX_S);
    tone.onended = () => { this.playing = null; };
    this.playing = { tone, start };
  }

  // Hết nguy hiểm thì ngừng, nhưng kêu đủ 1 giây để còn kịp nghe thấy.
  release() {
    if (this.playing) this.playing.tone.stop(Math.max(this.context.currentTime, this.playing.start + MIN_S));
  }

  stop() { this.playing?.tone.stop(); }
}
