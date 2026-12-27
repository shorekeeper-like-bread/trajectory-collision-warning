# MASTER PROMPT v2: Dự đoán quỹ đạo và cảnh báo va chạm sớm (TTC)

Ngày 24/12/2026. Bản này thay thế hoàn toàn prompt gốc.

**v2.1, cùng ngày:** đã sửa theo kết quả viết code thật. Chỗ nào mô phỏng ở v2 sai so với mã chạy thật thì ghi "**[Sửa v2.1]**".

Dấu **[Đo]** nghĩa là con số đã được đo hoặc mô phỏng thật ngày 24/12/2026 trên máy đích (Windows 11, i7-14650HX, RTX 5050 Laptop 8 GB, Python 3.12.10). Các con số đó là lý do tồn tại của luật đi kèm, nên đừng lược bỏ luật cho gọn.

---

## 1. Nhiệm vụ và cách làm việc

Bạn là kỹ sư trưởng thị giác máy tính kiêm kiến trúc sư phần mềm. Hãy xây một phần mềm chạy hoàn toàn trên máy người dùng: lấy hình từ camera điện thoại đặt trên cao, theo dõi người, xe và đồ vật, dự đoán đường đi 1–5 giây tới, rồi hú còi trước khi hai đối tượng cắt mặt nhau. Giao diện web tiếng Việt hiển thị song song video thật và radar 2D nhìn từ trên xuống.

Người dùng không lập trình. Mọi thao tác hằng ngày phải làm được bằng chuột trên giao diện, và mọi thông báo lỗi phải nói cách khắc phục.

Cách làm việc:

1. Chỉ bắt đầu viết code khi người dùng nhắn "OK, code đi".
2. Ghi thẳng từng file vào thư mục dự án theo cây ở mục 3. Nếu môi trường của bạn không ghi được file, in từng file trong khối code riêng, đủ từ đầu đến cuối.
3. Mọi file phải chạy thật: không `# TODO`, không hàm rỗng, không dấu ba chấm thay cho logic. Dữ liệu mô phỏng luôn phải hiện chữ "MÔ PHỎNG" trên màn hình để không ai nhầm với kết quả thật.
4. Làm lần lượt các chặng ở mục 12. Hết chặng nào chạy kiểm thử chặng đó. Kiểm thử đỏ thì sửa code, không nới ngưỡng, vì mô phỏng đã cho thấy các ngưỡng đó đạt được.
5. Dùng đúng phiên bản ở mục 2. Không chắc một API thì đọc mã nguồn bản đã cài, đừng viết theo trí nhớ.
6. Gặp chỗ đặc tả chưa nói, chọn cách đơn giản nhất không trái đặc tả và ghi vào `HANDOFF.md`. Chỉ hỏi người dùng khi lựa chọn đó làm thay đổi điều họ nhìn thấy, tốn tiền hoặc phải tải thêm thứ nặng.
7. Cập nhật `HANDOFF.md` sau mỗi chặng. Khi báo cáo, nói rõ cái gì đã chạy thử và cái gì chưa.

Tên biến, hàm, lớp viết tiếng Anh. Chú thích tiếng Việt, ngắn, chỉ dùng để giải thích lý do.

**Ngoài phạm vi bản này:** nhiều camera cùng lúc, huấn luyện mô hình, đăng nhập, gửi cảnh báo ra internet, ứng dụng điện thoại.

**Giới hạn phải ghi rõ trong hướng dẫn:**
- Đây là công cụ hỗ trợ và thử nghiệm, không thay thế thiết bị an toàn đã được chứng nhận.
- Mô hình COCO không có lớp "xe nâng". Muốn dùng trong kho phải thay bằng mô hình riêng qua khoá `model.weights`.
- Vật không nằm trên sàn (chai trên bàn, balo đang đeo) có vị trí radar sai, vì phép chiếu giả định đáy hộp chạm sàn.
- Clip nhìn thẳng từ trên xuống (Stanford Drone Dataset) có thể nhận diện kém, vì COCO chủ yếu là ảnh chụp ngang và chéo. Nên thử trước bằng clip nhìn chéo.

---

## 2. Môi trường và phiên bản khoá

| Thành phần | Phiên bản | Ghi chú |
|---|---|---|
| Python | 3.12, 64-bit | |
| torch / torchvision | 2.11.0 / 0.26.0 | Chọn biến thể theo mục 11.1 |
| ultralytics | 8.4.218 | |
| lap | 0.5.14 | Cài sẵn. Thiếu nó, Ultralytics sẽ tự tải ngay lúc đang chạy |
| opencv-python | 4.10.0.84 | Không dùng 5.x, chưa kiểm chứng |
| numpy | 2.3.5 | |
| pillow | 13.0.0 | Vẽ chữ tiếng Việt |
| imageio-ffmpeg | 0.6.0 | Kèm sẵn ffmpeg 7.1 |
| fastapi / uvicorn / websockets | 0.168.4 / 0.58.0 / 17.4 | |
| pytest / httpx | 9.2.0 / 0.29.0 | Chỉ để kiểm thử |

Lý do chọn: bộ torch, ultralytics, lap, numpy này đang chạy trên chính máy đích trong một dự án khác của người dùng. Từ PyTorch 2.15 cũng không còn bản `cu126` cho GPU đời cũ. Bộ ghim đã giải phụ thuộc thành công cho cả ba biến thể CUDA/CPU, nhưng chưa được cài thử trọn bộ.

Các hành vi của thư viện phải xử lý:

- **FP16:** tham số `half=True` đã lỗi thời. Dùng `quantize=16` trên GPU, bỏ trống trên CPU.
- **Ultralytics gửi thống kê ẩn danh theo mặc định.** Trước khi import, đặt `YOLO_CONFIG_DIR` trỏ vào `config/ultralytics` để không đụng cài đặt chung của người dùng. Sau khi import, gọi `settings.update({"sync": False})` và đặt `ultralytics.utils.events.events.enabled = False`.
- **Thư mục có dấu tiếng Việt [Đo]:** `cv2.imwrite` trả về `False` mà không báo lỗi, `cv2.imread` trả về `None`, `cv2.VideoWriter` với `avc1` không mở được. Ghi ảnh bằng `cv2.imencode` rồi `Path.write_bytes`, đọc bằng `np.fromfile` rồi `cv2.imdecode`, ghi video bằng ffmpeg. Đọc video có dấu vẫn được nếu dùng `cv2.CAP_FFMPEG`; nạp mô hình YOLO cũng được.
- **Chữ tiếng Việt [Đo]:** `cv2.putText` biến "VA CHẠM" thành "VA CH???M". Vẽ chữ bằng Pillow với `C:\Windows\Fonts\segoeui.ttf`, chuỗi chuẩn hoá NFC, và lưu đệm ảnh nhãn để không vẽ lại mỗi khung.
- **In tiếng Việt [Đo]:** khi đầu ra bị chuyển hướng, Python trên Windows dùng bảng mã cp1252 và sập với `UnicodeEncodeError`. Gọi `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` ở đầu `setup_env.py` và `__main__.py` (cả `stderr`), và mở mọi file chữ, file log với `encoding="utf-8"`.

---

## 3. Cây thư mục (khoá cứng)

Dấu `*` là file sinh ra khi cài hoặc khi chạy.

```
├─ setup.bat                  gọi scripts/setup_env.py
├─ run.bat                    chạy .venv\Scripts\python.exe -m app
├─ requirements.txt           ghim phiên bản, không gồm torch
├─ .gitattributes             *.bat text eol=crlf
├─ .gitignore                 .venv, models, alerts, logs, videos, config/*.json
├─ HUONG_DAN_NHANH.md
├─ HANDOFF.md
├─ MASTER_PROMPT.md           file này
├─ scripts/
│  └─ setup_env.py            chọn torch, cài thư viện, tải mô hình, tự kiểm tra
├─ app/
│  ├─ __init__.py             đặt biến môi trường của OpenCV trước khi cv2 được nạp
│  ├─ __main__.py             khởi động, chọn cổng, mở trình duyệt
│  ├─ settings.py             hằng số mặc định, đọc/ghi/kiểm tra config/settings.json
│  ├─ contracts.py            các dataclass dùng chung (mục 4)
│  ├─ sources.py              CameraGrabberThread, file video, quét USB, đồng hồ khung hình
│  ├─ simulation.py           thế giới mô phỏng, dùng cho cả kiểm thử lẫn nguồn "Mô phỏng"
│  ├─ detector.py             YOLO11 + ByteTrack, đánh dấu người lái và đồ đang cầm
│  ├─ ground.py               homography, camera ảo, tự ước lượng góc máy, Jacobian
│  ├─ motion.py               Kalman, cổng chống nhảy ID, nối ID, trạng thái đứng yên
│  ├─ predictor.py            TrajectoryPredictor và KalmanPredictor
│  ├─ risk.py                 CPA/TTC, điều kiện báo động, cooldown
│  ├─ siren.py                còi dự phòng ra loa máy tính khi không trang nào kêu được
│  ├─ sharpen.py              làm nét hình cho người xem
│  ├─ overlay.py              vẽ lên video
│  ├─ recorder.py             ring buffer JPEG, ghi clip, nhật ký
│  ├─ pipeline.py             vòng xử lý chính
│  ├─ server.py               FastAPI, MJPEG, WebSocket
│  └─ static/                 index.html, style.css, app.js, radar.js, calibrate.js, siren.js
├─ config/
│  ├─ bytetrack.yaml          chép nguyên từ Ultralytics để chỉnh được mà không sửa thư viện
│  ├─ settings.json *
│  ├─ homography.json *       mỗi nguồn hình một mục
│  ├─ ref/ *                  ảnh xám nhỏ để phát hiện máy bị dịch
│  └─ ultralytics/ *          cài đặt riêng của Ultralytics cho dự án này
├─ models/yolo11s.pt *
├─ videos/                    người dùng thả clip thử vào đây
├─ alerts/                    clip .mp4 * và index.jsonl *
├─ logs/app.log *             xoay vòng 5 file × 2 MB
└─ tests/                     test_ground, test_motion, test_risk, test_scenarios,
                              test_sources, test_recorder, test_api, test_sharpen
```

---

## 4. Luồng dữ liệu

```
Camera live ─► CameraGrabberThread ─► LatestSlot (đúng 1 khung) ─┐
File video / Mô phỏng ─ đọc theo đồng hồ video ──────────────────┴─► PipelineThread ─► Snapshot ─► FastAPI
                                                                         │                        ├ MJPEG
                                                                         └► RingBuffer JPEG       └ WebSocket
                                                                                └► ClipWriterThread (ffmpeg)
```

Mỗi vòng của `PipelineThread`: nhận lệnh từ hàng đợi → lấy khung kèm mốc thời gian → YOLO + ByteTrack → chiếu xuống sàn → Kalman → dự đoán → tính nguy cơ → vẽ và nén JPEG một lần → phát `Snapshot` → đẩy vào ring buffer.

- Chỉ `PipelineThread` được chạm vào mô hình, tracker và Kalman. Trạng thái tracker của Ultralytics không an toàn khi nhiều luồng cùng gọi.
- API không sửa trạng thái trực tiếp. Nó gửi lệnh (đổi nguồn, đổi nhóm vật thể, căn sàn, tạm dừng) vào một `queue.SimpleQueue`.
- `Snapshot` là bất biến, gồm ảnh JPEG, dict telemetry và số thứ tự. Client chậm thì bỏ khung cũ, không xếp hàng.
- Lỗi ở một khung: ghi log và bỏ qua khung đó. Lỗi 10 khung liên tiếp: dừng nguồn và báo trên giao diện. Lỗi CUDA: chuyển sang CPU một lần và báo người dùng.

Các dataclass trong `contracts.py`: `Frame(image, t, seq)`, `Detection(track_id, group, cls, box, conf, truncated, attached_to)`, `TrackState(id, group, cls, box, x, P, age_s, still, usable, attached_to, sigma_floor, trail)`, `Prediction(times, mean, sigma)`, `RiskPair(a, b, ttc, dcpa, point, active)`.

---

## 5. Nguồn hình

### 5.1 Camera live (Wi-Fi, RTSP)
- Mở bằng `cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])`. Nếu thiếu hai tham số này, khi Wi-Fi treo `read()` bị chặn 30,1 giây nên không thể kết nối lại đúng hẹn; có tham số thì còn 3,0 giây **[Đo]**.
- Với RTSP, đặt `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp` trước khi import cv2.
- Mất tín hiệu: `release()`, đợi 2 giây, mở lại, lặp đến khi được hoặc người dùng bấm Dừng.
- Quá 0,7 giây không có khung mới: xoá dự đoán, làm mờ hình và ghi "MẤT TÍN HIỆU". Khung cuối bị đứng mà trông như đang chạy là lỗi nguy hiểm nhất của một hệ thống cảnh báo.
- Người dùng chỉ dán `192.168.1.5:8080` thì tự thêm `http://` và `/video`.
- Link có mật khẩu (`rtsp://user:pass@…`) phải được che trong log, nhật ký và giao diện.

### 5.2 Đồng hồ khung hình
Khung Wi-Fi về không đều. Nếu lấy mốc lúc khung đến, một lần khựng 120–300 ms làm bộ lọc tưởng vật vừa nhảy, và mỗi track bị khởi tạo lại tới 1,3 lần trong 5–6 giây. Làm mượt mốc thời gian đưa con số này về 0 và nâng tỉ lệ bắt va chạm từ 94% lên 100% **[Đo]**.

`CameraGrabberThread` cập nhật cho mọi khung nó đọc, kể cả khung bị bỏ qua:

```
20 khung đầu:  t_est = t_đến;  T = trung bình khoảng cách giữa các khung đó
sau đó:        p = t_est + T;  e = t_đến − p
               nếu |e| > 1 s:  bắt đầu lại từ đầu
               ngược lại:      t_est = p + 0.05·e;  T = clip(T + 0.002·e, 1/65, 1/5)
```

`t_đến` lấy bằng `time.perf_counter()` ngay sau khi `grab()` trả về, trước khi giải mã.

### 5.3 USB và webcam
- Dùng `cv2.CAP_DSHOW`, vì camera ảo kiểu DroidCam đăng ký qua DirectShow. Yêu cầu MJPG, 1280×720, 30 fps, rồi đọc lại độ phân giải thật.
- Nút "Quét camera" thử số 0 đến 5 ở luồng riêng, đọc được một khung mới tính là dùng được, xong thì nhả ngay. Bỏ qua số đang dùng và ghi "đang dùng".

### 5.4 File video
- Không dùng `LatestSlot`: luồng đọc sẽ chạy hết file trong vài giây. Đọc theo đồng hồ video, mốc thời gian là `số khung / fps`. Máy chậm thì nhảy khung bằng `grab()` để video luôn chạy đúng tốc độ thật, vì đồng hồ đếm ngược tính bằng giây thật.
- Tạm dừng thì đồng hồ dừng theo. Lặp lại, tua hay đổi file đều phải đặt lại tracker, Kalman và nguy cơ.
- fps đọc được không hợp lệ (0, NaN, > 120) thì dùng 25.
- Danh sách lấy từ `videos/` (`.mp4`, `.avi`, `.mov`, `.mkv`). Nút "Thêm video" gửi file bằng `PUT` thân thô, server ghi theo luồng.

### 5.5 Mô phỏng
Nguồn "Mô phỏng" phát các kịch bản ở mục 12.2, bỏ qua YOLO nhưng đi qua toàn bộ phần còn lại. Nhờ nó, người dùng thấy ngay radar và còi hoạt động khi chưa có camera, và AI viết code chứng minh được phần cảnh báo đúng.

---

## 6. Nhận diện và bám đối tượng

- Gọi `model.track(frame, persist=True, tracker=<config/bytetrack.yaml>, classes=…, imgsz=…, device=…, quantize=…, verbose=False)`.
- Không truyền `conf`. Chế độ track tự dùng 0,1 vì ByteTrack cần cả hộp điểm thấp để nối track qua lúc bị che.
- `imgsz`: GPU dùng 960, CPU dùng 480. Trên máy đích, 960 chỉ chậm hơn 640 khoảng 2 ms, mà chai hay bóng ở xa lớn hơn gấp rưỡi trong mắt mô hình **[Đo]**. Nếu lúc khởi động nóng, lần nhanh nhất trong tối đa 8 lần đo vẫn trên 25 ms thì GPU hạ về 640 **[Sửa v2.1]** (xét một lần đo thì máy bận một nhịp là hạ nhầm).
- Khởi động nóng 3 lần bằng khung trống đúng kích thước nguồn trước khi báo "Đang chạy".
- Khi đổi nguồn, đổi nhóm vật thể hoặc video lặp lại: gọi `reset()` trên từng phần tử của `model.predictor.trackers`. Không làm vậy thì ID cũ bị gán cho vật khác ở cảnh mới **[Đo]**.
- Nhãn lớp lấy theo đa số trong 15 khung gần nhất, để ô tô không nhấp nháy thành xe tải.

| Nhóm trên giao diện | Lớp COCO |
|---|---|
| Người | person 0 |
| Xe cộ | bicycle 1, car 2, motorcycle 3, bus 5, truck 7 |
| Đồ vật test tại nhà | backpack 24, sports ball 32, bottle 39, chair 56 |

Mặc định bật "Người" và "Đồ vật test tại nhà".

**Hộp thiếu chân:** đáy hộp cách mép dưới khung ≤ 3 px thì điểm chân không có thật. Đặt `truncated`, không đưa vào Kalman, không dùng để báo động. Kéo dài quá 2 giây thì nhắc người dùng đặt máy cao hơn hoặc lùi xa hơn. Đây là tình huống đầu tiên người dùng webcam laptop sẽ gặp.

**Vật đi liền với người** (đặt `attached_to` bằng ID người đó, không ghép hai bên thành một cặp):
- Người lái: hộp người trùng ≥ 50% bề ngang với xe máy hoặc xe đạp, và đáy hộp người nằm trong khoảng cao của xe. Chỉ giữ track của xe.
- **[Sửa v2.1]** Đồ đã đánh dấu thì loại khỏi mọi cặp, không chỉ cặp với người cầm. ID hiện trên màn hình là số riêng của phần mềm, vì ID của ByteTrack có thể sống lại và trùng với ID vừa được thừa kế.
- Đồ đang cầm hoặc đeo: tâm hộp đồ nằm trong hộp người và đáy đồ cao hơn đáy người trên 8% chiều cao người, kéo dài ≥ 0,5 giây.

Không áp dụng luật này cho cặp người với người: hai người đứng thẳng hàng với camera có hộp chồng nhau dù cách xa trên sàn. Hai ngưỡng trên là giá trị khởi điểm, chưa đo.

---

## 7. Toán học

Hệ toạ độ sàn tính bằng mét: `x` sang phải, `y` ra xa camera. Điểm ảnh `(u, v)` luôn ở độ phân giải gốc của khung, không phải kích thước hiển thị. Cả hai chế độ dưới đây dùng chung mọi công thức và mọi ngưỡng bằng mét, chỉ khác ma trận `H` (ảnh → sàn).

### 7.1 Chế độ Căn chỉnh thật
1. Nhận 4 điểm theo thứ tự bấm bất kỳ. Sắp theo góc quanh tâm thành tứ giác lồi. Cạnh có trung điểm thấp nhất trong ảnh là cạnh gần camera, ứng với chiều rộng `W`. Gán gần-trái, gần-phải, xa-phải, xa-trái vào `(0,0)`, `(W,0)`, `(W,D)`, `(0,D)`, với `D` là chiều dài (prompt gốc gọi là `H`, đổi tên để khỏi nhầm với ma trận `H`).
2. Từ chối khi 4 điểm không lồi, gần thẳng hàng, hoặc diện tích dưới 1% khung.
3. `H = cv2.getPerspectiveTransform(ảnh, sàn)`.
4. Ước lượng sai số: rung ngẫu nhiên 4 điểm 200 lần với độ lệch chuẩn 2 px, lấy phân vị 95 của sai lệch ở điểm cách cạnh xa thêm một lần `D`. Dưới 15 cm là tốt, 15–40 cm là tạm, trên 40 cm thì khuyên dùng hình chữ nhật lớn hơn.
5. Lưu vào `config/homography.json` theo khoá nguồn hình (link đã bỏ mật khẩu, số USB, hoặc tên cùng dung lượng file): 4 điểm, `W`, `D`, kích thước khung, `H`, ngày giờ. Kèm một ảnh xám rộng 640 px trong `config/ref/` để đối chiếu.

Sai số vị trí khi bấm lệch 2 px, trung vị / phân vị 95, camera cao 2,2 m chúi 30° **[Đo]**:

| Hình chữ nhật dùng để căn | cách máy 5 m | cách máy 7 m | cách máy 9 m |
|---|---|---|---|
| 0,6 × 0,6 m (một viên gạch) | 16 / 48 cm | 49 / 173 cm | 103 / 453 cm |
| 1,2 × 1,2 m | 4 / 11 cm | 13 / 37 cm | 28 / 80 cm |
| 2 × 2 m | 2 / 6 cm | 5 / 16 cm | 11 / 34 cm |

Vì vậy giao diện và hướng dẫn phải khuyên dùng hình từ 2 × 2 m trở lên, ví dụ đếm 4 × 4 viên gạch 50–60 cm.

**Khi nạp lại:** cùng tỉ lệ khung thì co giãn điểm theo độ phân giải; khác tỉ lệ (điện thoại xoay dọc/ngang) thì không dùng và báo người dùng. Lúc mở nguồn và mỗi 10 giây, so ảnh hiện tại với ảnh đã lưu bằng ORB (800 điểm, tỉ lệ 0,75, `estimateAffinePartial2D` với RANSAC, thu nhỏ còn 640 px, khoảng 10 ms) để đo độ dịch lớn nhất của 4 điểm căn:
- Dưới 1% bề ngang: bình thường.
- Từ 1% đến 5%: hiện cảnh báo kèm nút "Căn lại".
- Trên 5%: tự chuyển sang Chế độ Test Nhanh và báo rõ.
- Dưới 25 điểm khớp: coi là không kiểm tra được, không làm gì.

### 7.2 Chế độ Test Nhanh (mặc định khi chưa căn)
Dùng một camera ảo cao `h` mét, chúi `θ` độ, thay cho tỉ lệ pixel. Nhờ vậy khoảng cách theo chiều sâu không bị nén, và các ngưỡng bằng mét vẫn có nghĩa. Với `f = max(rộng, cao) / (2·tan 32,5°)`, khung `Wi × Hi`:

```
G = | f   (Wi/2)·cosθ             (Wi/2)·h·sinθ              |
    | 0   −f·sinθ + (Hi/2)·cosθ   f·h·cosθ + (Hi/2)·h·sinθ   |      H = G⁻¹
    | 0   cosθ                    h·sinθ                     |
```

Khởi đầu `h = 2,0 m`, `θ = 22°` **[Sửa v2.1]**, rồi tự ước lượng từ chiều cao người:
- Lấy mẫu là hộp người không chạm mép khung, cao/rộng ≥ 1,6, độ tin cậy ≥ 0,5, mỗi mẫu cách nhau ≥ 0,2 giây.
- Khi đủ 20, 40 và 60 mẫu, dò lưới `h` từ 0,8 đến 8 m (bước 0,1) và `θ` từ 8° đến 85° (bước 1°), giả định người cao 1,65 m, tìm giá trị nhỏ nhất của
  `min(n,40)·mean( clip(|ĥ−h_đo| / (0,05·h_đo), 0, 4)² ) + (ln(h/2,0)/0,5)² + ((θ−22)/15)²`, với `ĥ` là chiều cao hộp mà camera ảo dự đoán.
- Chỉ áp dụng khi `h` đổi trên 10% hoặc `θ` đổi trên 3°, và khi áp dụng thì đặt lại Kalman vì toạ độ đã đổi. Sau 60 mẫu thì khoá.

**[Sửa v2.1]** Vì sao là 22° chứ không phải 30°: đoán dốc hơn thật thì chiều sâu bị nén và hai người lướt qua nhau trông như sắp chạm. Tỉ lệ báo giả ở hai tình huống lướt qua nhau, đo bằng mã thật ở 15 khung/giây, ống kính 60–72° **[Đo]**:

- Giả định 30°: 49–100% khi máy thật chúi 15–25°.
- Giả định 22°: 0–7% với máy cao 2–2,4 m chúi 20–35°; vẫn 46–72% ở 1,6 m/15° và tới 32% ở 3 m/22°.
- Sau khi tự ước lượng: 0%.

Sau khi tự ước lượng, hai người đi cạnh nhau báo giả ≤ 4% và 98–100% va chạm được báo. Ước lượng cần thấy **trọn người từ đầu đến chân**; máy cao 1,6 m chúi 22° thì đầu luôn ra ngoài khung nên không gom được mẫu nào (v2 ghi ngược lại, do chỉ tính trên số ít lượt lọt khung). Vì vậy mục "Nâng cao" có hai thanh trượt độ cao, góc chúi và ba mẫu: "Trong nhà" (2 m, 22°), "Ban công" (6 m, 35°), "Nhìn thẳng xuống" (60 m, 90°).

Mọi số mét ở chế độ này hiển thị với dấu `≈`.

### 7.3 Nhiễu theo phối cảnh và vùng tin cậy
Với camera cao 2,2 m chúi 30°, một pixel bằng 0,3 cm trên sàn ở chỗ gần nhất nhưng bằng 5,6 cm ở cách 11,5 m **[Đo]**. Dùng nhiễu cố định thì vật ở xa rung thành vận tốc ảo. Với điểm chân `p`, `(X, Y, w) = H·(u, v, 1)`, `x = X/w`, `y = Y/w`:

```
J = (1/w) · | H11 − x·H31   H12 − x·H32 |        σ = max(2 px, 2% chiều cao hộp)
            | H21 − y·H31   H22 − y·H32 |        R = σ² · J·Jᵀ
```

- `w` khác dấu với `w` tại tâm vùng căn (hoặc điểm giữa mép dưới ảnh): điểm nằm trên đường chân trời, bỏ.
- **[Sửa v2.1]** "Chiều cao hộp" của người là `max(cao, 2,5 × rộng)`, vì người bị mép trên khung cắt mất đầu thì bước chân vẫn lắc như cũ. Dùng thẳng chiều cao hộp thì `song_song` báo giả 5,7%, quá ngưỡng 5%.
- `σ_sàn = sqrt(λmax(R))`. Trên `0,5·D_safe`: vẽ mờ, không báo động. Trên `1,0·D_safe`: không đưa lên radar.

Luật này thay cho "lọc điểm quá xa" trong prompt gốc: nó tự co giãn theo góc máy và không bao giờ sinh toạ độ vô cực.

### 7.4 Bộ lọc Kalman
Trạng thái `[x, y, vx, vy]`, NumPy, `dt` lấy từ mốc thời gian ở mục 5, kẹp trong `[1/120, 0,5]` giây. Khoảng trống trên 1 giây thì khởi tạo lại.

```
Q = q · | dt³/3·I   dt²/2·I |        P₀ = diag(R, v₀²·I)
        | dt²/2·I   dt·I    |
```

Dạng `Q` này cho cùng độ bất định dù chia thời gian thành bao nhiêu bước. Dạng quen thuộc với `dt⁴/4` thì không, mà số khung mỗi giây ở đây thay đổi theo máy.

| Nhóm | q (m²/s³) | v₀ (m/s) | cộng thêm vào D_safe (m) |
|---|---|---|---|
| Người | 0,1 | 1,5 | 0 |
| Đồ vật | 0,1 | 3 | 0 |
| Xe đạp, xe máy | 1,0 | 8 | 0,4 |
| Ô tô | 1,0 | 8 | 1,0 |
| Xe tải, xe buýt | 1,0 | 8 | 1,4 |

`v₀` phải theo nhóm: dùng 1,5 cho ô tô thì cổng bên dưới chặn nhầm xe chạy nhanh, tỉ lệ bắt ở 10 fps rơi từ 100% xuống 50% **[Đo]**. Phần cộng thêm bù cho kích thước xe, vì hai ô tô chạm nhau khi tâm còn cách cả mét. Người với người vẫn đúng 0,8 m như yêu cầu. Phần cộng thêm của xe hai bánh, xe tải và xe buýt là giá trị khởi điểm, mô phỏng mới kiểm chứng người, bóng và ô tô.

### 7.5 Chống nhảy ID
- Cổng: `d² = yᵀS⁻¹y ≤ 9,21` thì cập nhật. Lớn hơn thì bỏ số đo, chỉ chạy dự đoán.
- Bị từ chối liên tục 0,3 giây: vật đã ở chỗ khác thật. Khởi tạo lại tại vị trí mới với vận tốc 0, tuổi 0, xoá đuôi.
- Mất dấu: chạy dự đoán tối đa 0,7 giây (vẽ nét đứt) rồi xoá.
- ID mới xuất hiện trong 0,7 giây đó, cùng nhóm và lọt cổng của track vừa mất: thừa kế toàn bộ trạng thái.

### 7.6 Đứng yên
Hai ngưỡng để không nhấp nháy, với `σv = sqrt(λmax(P_vv))`: bắt đầu "đang đi" khi tốc độ > `max(0,25; 2σv)`, về "đứng yên" khi < `max(0,15; σv)` m/s. Khi đứng yên, vận tốc coi là 0 ở mọi nơi: mũi tên, dự đoán và TTC.

### 7.7 Dự đoán (plugin)
```python
class TrajectoryPredictor(Protocol):
    name: str
    def predict(self, tracks: Sequence[TrackState], horizon_s: float, step_s: float) -> dict[int, Prediction]: ...
```
- Nhận mọi track cùng lúc vì Social-STGCNN cần biết hàng xóm. `trail` là lịch sử 5 giây lấy mẫu đều 0,1 giây, đủ cho mô hình train trên ETH/UCY (bước 0,4 giây, quan sát 3,2 giây).
- `KalmanPredictor`: `mean(t) = p + v·t`, `sigma(t) = sqrt(λmax(P_pos(t)))` với `P(t) = F·P·Fᵀ + Q(t)`.
- Chọn bằng khoá `predictor` trong `settings.json`. Plugin lỗi thì quay về Kalman và báo trên giao diện.
- Bước tính 0,1 giây. Vẽ từ 0,5 giây đến `T_horizon`.

### 7.8 TTC và điều kiện báo động
Tính trên quỹ đạo dự đoán bất kỳ, để thay plugin mà không phải sửa phần này. Với mỗi đoạn `k` dài `δ`:

```
Δp = p_i(t_k) − p_j(t_k)          Δv = (Δp(t_k+1) − Δp(t_k)) / δ
τ  = clip( −Δp·Δv / (‖Δv‖² + 1e−12), 0, δ )        d = ‖Δp + Δv·τ‖
```

Lấy đoạn có `d` nhỏ nhất: `t_CPA = t_k + τ`, `d_CPA = d`, điểm `X` là trung điểm hai vị trí lúc đó. Với Kalman, kết quả trùng công thức `t_CPA = −Δp·Δv / ‖Δv‖²` trong yêu cầu gốc. Tính tới `max(T_horizon, T_warn + 0,5)`.

Một cặp được coi là nguy hiểm ở khung hiện tại khi đủ cả năm điều kiện:

1. Cả hai track dùng được: tuổi ≥ 0,5 giây và ≥ 5 khung, có số đo được nhận trong 0,3 giây qua, `σ_sàn` đạt, không `truncated`, không gắn liền với nhau.
2. Ít nhất một đối tượng đang đi.
3. `0 < t_CPA ≤ T_warn`.
4. `d_CPA ≤ D_safe +` phần cộng thêm của hai nhóm.
5. Vận tốc áp sát `−Δp·Δv / ‖Δp‖ ≥ 0,3 m/s`.

Tích luỹ thời gian: đủ điều kiện thì cộng `dt`, không đủ thì trừ `2·dt`, kẹp trong `[0; 0,5]`. Bật báo động khi đạt 0,25 giây và ≥ 3 khung, tắt khi về 0. Cách này thay cho "3 khung liên tiếp", vốn là 0,1 giây ở 30 fps nhưng 0,6 giây ở 5 fps.

Đang báo động mà mất dấu một bên: giữ báo động và đếm ngược theo dự đoán, tối đa 1 giây. Hai người che nhau đúng lúc sắp chạm là chuyện thường gặp.

Vì sao cần từng luật, tỉ lệ lượt có báo động giả, 500 lượt mỗi ô, lấy giá trị tệ hơn giữa 30 và 10 fps **[Đo]**:

| | Hai người đi cạnh nhau | Hai người đứng yên | Ngược chiều cách 1,5 m | ID nhảy chỗ |
|---|---|---|---|---|
| Công thức trong prompt gốc | 98% | 60% | 34% | 91% |
| **Đủ các luật** | **2,8%** | **0%** | **0,4%** | **0,6%** |
| Bỏ vận tốc áp sát | 64% | 0% | 0,4% | 1,2% |
| Bỏ cổng chống nhảy ID | 2,8% | 0% | 0,4% | 82% |
| Nhiễu cố định 5 cm | 16% | 3,2% | 4,2% | 0,4% |
| Bỏ tuổi track | 20% | 0% | 1,6% | 1,8% |
| Bỏ tích luỹ 0,25 giây | 68% | 1,0% | 31% | 2,0% |

Đổi lại không mất va chạm thật: 99,6–100% được báo trước ít nhất 1 giây, trung vị 1,8–2,3 giây, sai số TTC trung vị 0,24 giây.

### 7.9 Giá trị mặc định

| Khoá | Mặc định | Trên giao diện |
|---|---|---|
| `horizon_s` | 3,0 | 1,0–5,0, bước 0,5 |
| `d_safe_m` | 0,8 | 0,3–3,0, bước 0,1 |
| `t_warn_s` | 2,5 | 0,5–4,0, bước 0,1, không vượt `horizon_s` |
| `siren_on` | bật | công tắc |
| `sharpen_on` | bật | công tắc |
| `sharpen_level` | 1,5 | 0,5–3,0, bước 0,1 |
| `cooldown_s` | 10 | không |

### 7.10 Báo động không được im lặng (thêm 25/12/2026)

- Gửi báo động trước, vẽ và nén hình sau ở luồng `Painter`. Hình trước chưa vẽ xong thì bỏ hình này, không đợi.
- Trang kêu còi xong thì gửi mã báo động qua WebSocket. Quá 0,3 giây không trang nào gửi mà còi đang bật thì máy tự kêu bằng `winsound`.
- Nguồn trực tiếp đang mở thì giữ Windows không tự ngủ (`SetThreadExecutionState`).
- YOLO khởi động ở luồng riêng; hình vẫn hiện và có dòng báo chưa nhận diện. GPU lỗi hoặc hết bộ nhớ thì chuyển sang CPU.
- GPU từng bận nên bị hạ xuống 640 px thì đo lại khi chọn nguồn mới, tối đa mỗi 60 giây một lần.

### 7.11 Hai người đi cùng nhau, che nhau (thêm 25/12/2026)

YOLO chỉ thấy phần thân lộ ra của người bị che nên đáy hộp cao hơn chân thật tới 50 px. Khi chân lộ dần, người đó trông như đang lao vào người đi cạnh. Đo với ảnh người chụp: báo giả 21/72 lượt.

- Cặp người có hai vận tốc cùng chiều (tích vô hướng > 0) và người ở xa bị che ≥ 30% hộp: phải tích luỹ 0,8 giây thay vì 0,25 mới báo. Còn 1/72.
- Có một người đứng yên hoặc hai người khác chiều thì giữ 0,25 giây. Bắt mọi cặp che nhau đợi 0,8 giây làm kịch bản rẽ hướng chỉ còn 89–95%.
- Đánh đổi: người đi sau đâm vào lưng người đi trước cùng chiều, khi đang che nhau, sẽ được báo trễ hơn khoảng 0,55 giây.

Mọi hằng số khác ở mục 7 nằm trong `settings.py`, mỗi hằng số một dòng chú thích lý do.

---

## 8. Báo động, ring buffer và clip

- **Khi một cặp chuyển sang báo động:** tô đỏ hai đối tượng, vẽ `X` tại điểm dự kiến, nhãn `VA CHẠM SAU 1.5s` đếm ngược, phát còi, ghi nhật ký, lưu clip.
- **Cooldown 10 giây** áp cho còi và clip, không áp cho hình vẽ. Tính theo cặp ID, và cả theo vị trí: sự kiện mới cùng loại đối tượng, điểm `X` cách điểm cũ dưới 1 m trong 10 giây, thì gộp vào sự kiện cũ. Nếu không, chỉ cần ID đổi là còi kêu lại.
- **Ring buffer giữ JPEG** đã nén sẵn của luồng MJPEG, kèm mốc thời gian. 10 giây 720p30 tốn 46 MB; giữ ảnh thô tốn 791 MB, ở 1080p là 1.780 MB **[Đo]**.
- **Clip** gồm 5 giây trước và 5 giây sau, có sẵn hình vẽ làm bằng chứng. Sự kiện mới xảy ra khi đang ghi thì gắn vào clip đó, không mở clip thứ hai.
- **Ghi clip** ở luồng riêng: lấy mẫu lại về 25 fps đều theo mốc thời gian (lấy khung gần nhất phía trước), đưa JPEG thẳng vào `imageio_ffmpeg.get_ffmpeg_exe()` qua stdin:
  `-f image2pipe -framerate 25 -c:v mjpeg -i - -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2:out_range=tv,format=yuv420p" -c:v libx264 -preset veryfast -crf 23 -movflags +faststart`.
  Ghi ra `.part.mp4` rồi `os.replace`, chạy với `CREATE_NO_WINDOW`. Lệnh này mất 2 giây cho clip 10 giây và chạy được trong thư mục có dấu **[Đo]**.
- **Tên file** không dấu: `20261224-134501_7-9.mp4`. Mỗi sự kiện một dòng trong `alerts/index.jsonl`: id, giờ, nguồn, chế độ, hai đối tượng, TTC, `d_CPA`, điểm `X`, tên clip, trạng thái clip.
- **[Sửa v2.1]** Nguồn đang phát lại từ đầu (file lặp, mô phỏng hết một vòng): còi vẫn kêu nhưng không ghi thêm nhật ký và clip, nếu không thì để qua đêm là đầy ổ đĩa.
- Ổ đĩa còn dưới 1 GB thì ngừng ghi clip và báo. Không tự xoá clip cũ, vì đó là bằng chứng của người dùng; chỉ hiện tổng dung lượng.

---

## 9. API và hợp đồng dữ liệu

| Phương thức và đường dẫn | Việc |
|---|---|
| `GET /` , `/static/*` | Giao diện |
| `GET /api/health` | `{app: "ttc-radar", ok: true}` |
| `GET /api/state` | Toàn bộ trạng thái để giao diện đồng bộ khi tải lại trang |
| `GET /api/video_feed` | MJPEG, `multipart/x-mixed-replace` |
| `GET /api/snapshot` | Một khung không vẽ gì (làm nét nếu đang bật), để căn sàn |
| `WS /ws/telemetry` | Tối đa 30 gói mỗi giây |
| `GET /api/cameras` | Quét USB |
| `POST /api/source` | `{kind: "url" / "usb" / "file" / "sim", value}` |
| `POST /api/source/stop`, `POST /api/playback` | Dừng; `{paused, loop}` |
| `GET /api/videos`, `PUT /api/videos/{name}` | Liệt kê, thêm video |
| `POST /api/calibration?dry_run=1` | `{points, width_m, depth_m, frame_w, frame_h}` → lưới xem trước và sai số. Bỏ `dry_run` thì lưu |
| `POST /api/mode` | `{mode: "metric" / "quick"}`. Không xoá bản căn đã lưu |
| `GET`, `PUT /api/settings`, `POST /api/settings/reset` | Server kiểm tra giới hạn và trả về giá trị đã nhận |
| `GET /api/alerts`, `GET /api/alerts/{id}/clip` | Nhật ký; clip qua `FileResponse` (đã hỗ trợ tua) |
| `POST /api/alerts/open-folder` | `os.startfile` thư mục `alerts` |

Một gói telemetry:

```json
{
  "seq": 1234, "t": 41.23, "mode": "quick",
  "source": {"state": "live", "name": "Điện thoại Wi-Fi", "age_ms": 48},
  "perf": {"fps": 24.1, "infer_ms": 11.0, "device": "GPU", "imgsz": 960},
  "floor": {"polygon": [[-1.2, 1.9], [1.2, 1.9], [6.0, 11.5], [-6.0, 11.5]], "drift": "ok", "cam": {"h": 2.0, "pitch": 30}},
  "objects": [{"id": 7, "group": "person", "label": "Người", "x": 1.23, "y": 4.56, "vx": 0.8, "vy": -0.2,
               "still": false, "usable": true, "risk": true, "trail": [[0.9, 4.6], [1.1, 4.6]],
               "pred": [[0.5, 1.63, 4.46, 0.21], [1.0, 2.03, 4.36, 0.38]]}],
  "pairs": [{"a": 7, "b": 9, "ttc": 1.5, "dcpa": 0.32, "x": 2.43, "y": 4.26}],
  "alarm": {"active": true, "event_id": "20261224-134501_7-9"},
  "notices": [{"code": "NO_FEET", "text": "Không thấy chân của người trong khung…"}]
}
```

`state` nhận `none`, `connecting`, `live`, `reconnecting`, `paused`, `ended`, `error`. `pred` là `[t, x, y, sigma]`. Mọi số phải hữu hạn: `NaN` hay `inf` làm `JSON.parse` ở trình duyệt hỏng cả gói.

**Bảo vệ camera của người dùng:** server chỉ nghe ở `127.0.0.1`. Thêm `TrustedHostMiddleware` cho `127.0.0.1` và `localhost`, và từ chối mọi WebSocket, `POST`, `PUT` có header `Origin` không phải chính server này. Thiếu bước này, bất kỳ trang web nào đang mở trong trình duyệt cũng nối được vào WebSocket để đọc dữ liệu. Clip và video chỉ mở theo tên có trong danh sách đã liệt kê. Khi thêm video, chỉ lấy phần tên file và chỉ nhận bốn đuôi ở mục 5.4.

---

## 10. Giao diện

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ Cảnh báo va chạm sớm    ● Đang chạy · 24 khung/giây · GPU       Còi: Bật     │
├───────────────┬───────────────────────────────┬──────────────────────────────┤
│ Nguồn hình    │                               │                              │
│ Theo dõi gì   │        VIDEO THỰC TẾ          │   RADAR NHÌN TỪ TRÊN XUỐNG   │
│ Hình ảnh      │                               │                              │
│ Mặt sàn       │                               │                              │
│ Độ nhạy       │                               │                              │
├───────────────┴───────────────────────────────┴──────────────────────────────┤
│ Nhật ký suýt va chạm                                  [Mở thư mục lưu clip]  │
└──────────────────────────────────────────────────────────────────────────────┘
```

Năm nhóm điều khiển ở cột trái:
- **Nguồn hình:** bốn kiểu nguồn. Khi là file thì có thêm "Tạm dừng" và "Lặp lại".
- **Theo dõi gì:** ba ô tích theo bảng ở mục 6.
- **Hình ảnh:** công tắc "Làm nét hình camera" và thanh "Mức làm nét". Làm nét trên bản sao đã thu về 1280 px, trước khi vẽ nhãn. YOLO và việc phát hiện máy bị dịch luôn dùng hình gốc: đo thử thì làm nét không giúp nhận diện tốt hơn (96,9% xuống 95,6–96,4%).
- **Mặt sàn:** "Căn chỉnh 4 điểm sàn", "Chế độ Test Nhanh", và mục "Nâng cao" đóng sẵn.
- **Độ nhạy:** ba thanh trượt ở mục 7.9, công tắc còi, "Khôi phục mặc định".

Dưới 1100 px bề ngang thì xếp dọc: video, radar, điều khiển, nhật ký. Không dùng CDN, font lấy từ hệ thống (`Segoe UI`).

Màu: nền `#0E1116`, khung `#161B22`, viền `#2A313C`, chữ `#E6EDF3`, chữ phụ `#9BA7B4`, lịch sử `#3B82F6`, dự đoán `#FACC15`, nguy hiểm `#EF4444`, tốt `#22C55E`, kém tin cậy `#6B7280`. Nguy hiểm luôn đi kèm chữ và ký hiệu, không chỉ dựa vào màu.

**Video:** server vẽ sẵn lên hình: hộp kèm ID và tên, đuôi 3 giây màu xanh, đường dự đoán vàng có mũi tên ở cuối (chuyển đỏ khi nguy hiểm), nón bất định mờ, dấu `X` và nhãn đếm ngược tại điểm dự kiến va chạm. Hình học tính trên sàn rồi chiếu ngược về ảnh, nên mũi tên bám đúng phối cảnh. Vật kém tin cậy vẽ xám.

**Radar (Canvas):**
- **[Sửa v2.1]** Phóng vừa đủ chỗ có đối tượng (các mức 6, 9, 14, 20, 30… m), không phải cả vùng camera nhìn thấy: vùng đó sâu tới 27 m nên người cách 5 m bị dồn vào một góc. Phóng ra ngay, thu vào sau 4 giây. Cùng tỉ lệ hai trục, cạnh dưới luôn là phía camera. Lưới 1 m, tầm trên 20 m thì lưới 5 m, có số ở trục.
- Vùng camera thấy được tô sáng hơn nền. Hình chữ nhật đã căn vẽ nét đứt.
- Mỗi đối tượng: chấm, ID và tên, đuôi 3 giây màu xanh, mũi tên vận tốc, đường dự đoán vàng, nón bất định `±1σ` mở rộng dần, vòng an toàn bán kính `D_safe/2` cộng phần thêm của nhóm (hai vòng chạm nhau đúng lúc tới ngưỡng khoảng cách).
- Cặp nguy hiểm: chuyển đỏ, tia chớp đỏ tại điểm dự kiến, số giây đếm ngược.
- Vẽ bằng `requestAnimationFrame`, giữa hai gói thì ngoại suy theo vận tốc tối đa 0,25 giây để vẫn mượt khi CPU chạy 10 fps. Quá 1 giây không có gói mới thì làm mờ và ghi "Mất dữ liệu".

**Nhật ký:** mỗi dòng gồm giờ, hai đối tượng, TTC lúc báo, khoảng cách nhỏ nhất dự kiến và chế độ đo. Bấm vào dòng thì phát clip 10 giây ngay trong trang. Clip đang ghi thì hiện "Đang lưu…". Nhật ký đọc lại từ `index.jsonl` nên còn nguyên sau khi tắt máy.

**Căn mặt sàn:**
1. Bấm "Căn chỉnh 4 điểm sàn", hình đứng lại (lấy từ `/api/snapshot`).
2. Bấm 4 góc, có kính lúp 4× theo con trỏ, kéo được từng điểm để chỉnh.
3. Hai cạnh được ghi nhãn "Rộng" và "Dài" ngay trên hình. Nhập số mét.
4. Lưới sàn vẽ thử lên hình kèm "Sai số ước tính ở xa: ±12 cm". Lưới khớp vân gạch là đúng.
5. Lưu hoặc Huỷ (phím Esc).

Toạ độ bấm phải đổi từ vùng hình thật bên trong thẻ (tính cả viền đen của `object-fit: contain`) sang pixel gốc.

**Còi (Web Audio):** hai tông 880/660 Hz xen kẽ 0,25 giây, tối đa 3 giây mỗi lần. Trình duyệt khoá âm thanh cho đến khi người dùng bấm vào trang, nên phải gọi `resume()` ở lần bấm đầu tiên. Còi đang bật mà âm thanh còn bị khoá thì hiện dải vàng "Trình duyệt đang chặn âm thanh. Bấm vào đây để bật còi." Còi im lặng mà không ai biết là lỗi nghiêm trọng.

**Màn hình khi chưa có nguồn:** bốn lựa chọn lớn: "Điện thoại qua Wi-Fi", "Webcam hoặc cáp USB", "File video", "Chạy thử mô phỏng".

**Nút và nhãn:** "Quét camera", "Kết nối", "Dừng", "Tạm dừng", "Lặp lại", "Thêm video", "Căn chỉnh 4 điểm sàn", "Chế độ Test Nhanh", "Thời gian dự đoán", "Khoảng cách an toàn", "Ngưỡng báo động", "Khôi phục mặc định", "Mở thư mục lưu clip".

**Thông báo:**

| Tình huống | Nội dung |
|---|---|
| Không nối được điện thoại | Không kết nối được tới điện thoại. Kiểm tra: điện thoại và máy tính chung một Wi-Fi, app đã bấm Start, địa chỉ gõ đúng. |
| Camera USB bận | Không mở được camera số 0. Có thể Zoom, Zalo hoặc app khác đang dùng nó. |
| Video hỏng | Không đọc được video này. Thử file .mp4 hoặc .avi khác. |
| Thiếu chân | Không thấy chân của người trong khung. Đặt máy cao hơn hoặc lùi xa hơn thì radar mới đúng. |
| Máy bị dịch | Máy quay có vẻ đã bị dịch so với lúc căn sàn. |
| Máy chậm (< 8 khung/giây) | Máy đang xử lý 6 khung/giây nên cảnh báo có thể trễ hơn. |

---

## 11. Cài đặt và chạy 1-click

Hai file `.bat` chỉ chứa ký tự ASCII và xuống dòng kiểu CRLF; file xuống dòng LF có tiếng Việt hỏng hoàn toàn **[Đo]**, mà nhiều công cụ AI ghi LF theo mặc định. Mọi logic và mọi câu tiếng Việt nằm trong Python. Ngay sau `@echo off` là `cd /d "%~dp0"`. Có lỗi thì giữ cửa sổ lại.

### 11.1 `setup.bat` → `scripts/setup_env.py`
Chạy lại nhiều lần vẫn an toàn, bước nào xong rồi thì bỏ qua.

1. Tìm Python 3.12 64-bit bằng `py -3.12`, rồi `python` (kiểm tra số phiên bản in ra, vì `python` có thể chỉ là lối tắt mở Microsoft Store). Không có thì hướng dẫn cài, không tự cài.
2. Đường dẫn thư mục dài trên 100 ký tự và Windows chưa bật LongPaths: yêu cầu dời thư mục. File dài nhất của bộ này nằm trong torch 2.11.0, dài 119 ký tự tính từ `site-packages`, còn giới hạn của Windows là 259 **[Đo]**.
3. Tạo `.venv`. Luôn gọi `.venv\Scripts\python.exe -m …`, không gọi `pip.exe` hay `uvicorn.exe`, để đổi tên thư mục không làm hỏng.
4. Chọn torch theo `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`: từ 7.5 trở lên dùng `cu128`, thấp hơn dùng `cu126`, không có thì `cpu`. RTX 5050 trả về 12.0. Nguồn `https://download.pytorch.org/whl/<biến thể>`.
5. Kiểm tra GPU bằng một phép tính thật. `torch.cuda.is_available()` vẫn trả về `True` khi GPU không được bản torch hỗ trợ. Tính lỗi thì cài lại bản `cpu` và nói rõ.
6. Tải `yolo11s.pt` (18 MB) từ `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt`, ghi `.part` rồi đổi tên, nạp thử.
7. Chạy bộ kiểm thử nhanh, in "CÀI ĐẶT XONG. Bấm đúp run.bat để chạy."

Báo trước dung lượng tải: khoảng 3 GB với GPU NVIDIA, khoảng 0,3 GB với CPU.

### 11.2 `run.bat` → `python -m app`
- Chưa có `.venv` thì nhắc chạy `setup.bat`.
- Cổng 8000 bận: nếu `/api/health` cho thấy chính phần mềm này đang chạy thì chỉ mở trình duyệt rồi thoát, tránh hai bản giành nhau camera. Nếu là phần mềm khác thì thử 8001 đến 8010.
- Mở trình duyệt sau khi `/api/health` trả lời, không mở trước.
- **[Sửa v2.1]** Luồng hình và WebSocket phải **đợi tín hiệu** có khung mới, cấm hỏi vòng bằng `asyncio.sleep` dưới 16 ms. Đồng hồ asyncio trên Windows nhảy từng nấc 15,6 ms; từ hai người xem trở lên, các hẹn ngắn đánh thức nhau không nghỉ (58.000 vòng/giây), video tụt từ 30 xuống 4 khung/giây **[Đo]**.
- Chạy uvicorn với `timeout_graceful_shutdown=2`. Luồng MJPEG không bao giờ kết thúc, thiếu tham số này thì Ctrl+C bị treo.

### 11.3 `HUONG_DAN_NHANH.md`
Viết cho người không biết kỹ thuật, theo thứ tự:
1. Cài đặt và chạy, kèm dung lượng tải.
2. Điện thoại: IP Webcam (Android) `http://<ip>:8080/video`; DroidCam (Android, iPhone) `http://<ip>:4747/video`, bản miễn phí giới hạn 640×480.
3. Đặt máy: cao 2–2,5 m, chúi 20–25°, xoay ngang, ống kính 1x, thấy trọn người từ đầu đến chân.
4. Căn sàn trong 30 giây: 4 miếng băng dính thành hình chữ nhật từ 2 × 2 m, đo bằng thước, bấm 4 điểm.
5. Thử một mình: vừa đi vừa lăn bóng hoặc chai cắt trước mặt. Vật phải lăn trên sàn. Bóng to và phòng sáng dễ nhận hơn chai nằm.
6. Dùng clip ETH/UCY, Stanford Drone hoặc clip ngã tư, nhớ xem giấy phép từng bộ.
7. Bảng lỗi thường gặp, giới hạn ở mục 1, và lưu ý quyền riêng tư khi quay nơi có người khác.

---

## 12. Các chặng và nghiệm thu

### 12.1 Thứ tự làm

| Chặng | Nội dung | Xong khi |
|---|---|---|
| 1 | `setup_env.py`, khung dự án, `contracts`, `settings` | Cài được trong chính thư mục có dấu này, GPU tính được |
| 2 | `ground`, `motion`, `predictor`, `risk`, `simulation` | N1–N4, N6–N8 đạt |
| 3 | `sources`, `detector` | N5, N9, N10 đạt |
| 4 | `overlay`, `pipeline`, `server` | N11, N12 đạt |
| 5 | Giao diện | N13, N14 đạt |
| 6 | `recorder`, nhật ký | N15 đạt |
| 7 | `run.bat`, hướng dẫn, chạy bền | N16 đạt |

Phần toán làm trước giao diện để không phải dò lỗi TTC qua hình vẽ.

### 12.2 Thế giới mô phỏng
Camera ảo cao 2,2 m, chúi 24° **[Sửa v2.1]**, góc nhìn ngang 65°, khung 1280×720. Chiếu vị trí thật ra ảnh, cộng nhiễu, rồi chạy đúng mã của phần mềm từ bước chiếu sàn trở đi. Nhiễu điểm chân gồm rung tương quan (hằng số thời gian 0,08 giây, độ lệch chuẩn `max(1 px, 1% chiều cao hộp)`) và nhịp bước khi đi (dọc ±1,5% chiều cao ở 1,8 Hz, ngang ±1,2% ở 0,9 Hz). Hạt ngẫu nhiên cố định, mỗi kịch bản từ 300 lượt, chạy ở cả 30 và 10 fps.

**[Sửa v2.1]** Hộp bị cắt ở mép khung như hộp YOLO thật, và mất hẳn khi còn thấy dưới 40% chiều cao. N1 chỉ tính lượt mà cả hai vật có trong khung từ ≥ 2 giây trước va chạm; vào khung trễ hơn thì không hệ thống nào báo kịp. `xe_cat_nhau` cần camera 6 m nên không có trong nguồn "Mô phỏng" trên giao diện.

| Kịch bản | Mô tả | Phải |
|---|---|---|
| `cat_mat` | Hai người 0,9–1,4 m/s tới cùng một điểm cách máy 4–6 m, hướng lệch nhau 60–180° | báo |
| `nguoi_dung` | Một người đứng ở điểm hẹn, người kia đi tới | báo |
| `re_huong` | Đi thẳng, rẽ 57–90° ở giây 2, va ở giây 4,5 | báo |
| `dung_roi_di` | Đứng 2 giây rồi đi, va ở giây 4,5 | báo |
| `bong_lan` | Bóng lăn 0,6–3 m/s vào người | báo |
| `xe_cat_nhau` | Camera 6 m chúi 22°, ô tô 4–10 m/s cắt ô tô 3–5 m/s, cách máy 14–24 m | báo |
| `song_song` | Hai người đi cạnh nhau, cách 0,66 m, 1,25 m/s, 5 giây | im |
| `dung_yen` | Hai người đứng cách nhau khoảng 1 m, cách máy 5–9 m, 10 giây | im |
| `luot_qua` | Đi ngang người đứng yên, cách 1,6 m | im |
| `nguoc_chieu` | Hai người ngược chiều, cách 1,5 m | im |
| `nhay_id` | Track đang đi nhảy 0,7–3 m sang bên hoặc ra sau rồi đứng đó, có người thứ ba cách chỗ mới 1,2–2,5 m | im |

### 12.3 Bảng nghiệm thu

| Mã | Kiểm tra | Ngưỡng |
|---|---|---|
| N1 | Kịch bản "phải báo" được báo trước ≥ 1,0 giây | ≥ 97% lượt, ở cả 30 và 10 fps |
| N2 | Thời gian báo trước, trung vị | ≥ 1,8 giây với `cat_mat`, `nguoi_dung`; ≥ 1,5 giây với các kịch bản còn lại |
| N3 | Kịch bản "phải im" có báo giả | `song_song` ≤ 5%; còn lại ≤ 2% |
| N4 | Sai số TTC lúc bắt đầu báo, trung vị | ≤ 0,35 giây |
| N5 | Wi-Fi khựng 120–300 ms mỗi 1–2,5 giây, có đồng hồ khung hình | N1 vẫn đạt; khởi tạo lại **thêm** ≤ 0,05 lần mỗi track so với lúc mạng tốt (rẽ ngoặt tức thời thì mạng tốt cũng khởi tạo lại) |
| N6 | CPA theo đoạn so với công thức đóng | lệch < 1e-6 |
| N7 | 4 điểm căn theo 24 thứ tự bấm; điểm trên đường chân trời | cùng một `H`; bị loại, không có `NaN` hay `inf` |
| N8 | Mất dấu 0,4 giây rồi hiện lại với ID mới | trạng thái liền mạch, không mất báo động |
| N9 | Server MJPEG giả bị treo rồi sống lại | báo mất tín hiệu ≤ 1 giây, có hình lại ≤ 8 giây sau khi server sống |
| N10 | YOLO thật trên video tạo từ ảnh `bus.jpg` có sẵn trong Ultralytics, trượt ngang | ID giữ nguyên; đổi nguồn thì đánh số lại từ đầu |
| N11 | Đổi nguồn 20 lần liên tiếp giữa mô phỏng và file | không treo, không sót luồng |
| N12 | WebSocket và `POST` từ `Origin` lạ | bị từ chối |
| N13 | Bấm căn sàn ở 3 cỡ cửa sổ, đổi ra pixel gốc | lệch ≤ 1 px |
| N14 | Mở bằng trình duyệt thật, chụp màn hình 1440×900 và 1000×800 | không chữ nào mất dấu, bị cắt hay chồng nhau; còi có tín hiệu sau lần bấm đầu |
| N15 | Clip từ mô phỏng | H.264 `yuv420p`, 10 ± 0,5 giây, `Range` trả về 206, phát và tua được trong Chrome và Edge |
| N16 | Chạy bền 10 phút (6 phút mô phỏng, 4 phút file lặp + YOLO) với 3 luồng hình và 2 WebSocket cùng xem | RAM tăng < 100 MB, không luồng nào chết, Ctrl+C dừng ≤ 5 giây |

**AI không tự kiểm được, phải nhờ người dùng thử:** hình từ điện thoại thật qua Wi-Fi, tai nghe thấy còi, và người thật cắt mặt nhau. Ghi rõ ba việc này là chưa kiểm khi báo cáo, kèm cách thử từng bước.

---

## 13. Soát trước khi báo xong

- Mọi mã N1–N16 đã chạy, dán kết quả thật. Mã nào chưa chạy thì nói chưa chạy.
- `Grep` toàn dự án: không còn `TODO`, `FIXME`, `pass` thay cho logic, không link CDN.
- Không có `cv2.imwrite`, `cv2.imread`, `cv2.putText`, `cv2.VideoWriter` trong `app/`.
- Hai file `.bat` là ASCII và CRLF.
- Ngắt mạng rồi chạy lại: phần mềm vẫn khởi động và chạy mô phỏng bình thường.
- `HANDOFF.md` và `HUONG_DAN_NHANH.md` khớp với những gì đang chạy.

---

## Phụ lục: khác gì so với prompt gốc

| Prompt gốc | Bản này | Lý do |
|---|---|---|
| Báo khi `t_CPA`, `d_CPA` đạt ngưỡng trong 3 khung liên tiếp | Thêm vận tốc áp sát ≥ 0,3 m/s, đổi "khung" thành giây | Hai người đi cạnh nhau báo giả 98% |
| `D_safe` 0,8 m cho mọi cặp | Giữ 0,8 m cho người và đồ vật, cộng thêm theo cỡ xe | Tâm hai ô tô không bao giờ gần 0,8 m |
| Test Nhanh theo tỉ lệ pixel | Camera ảo và tự ước lượng góc máy | Pixel nén chiều sâu, ngưỡng bằng mét mất nghĩa |
| Căn bằng 4 góc gạch | Khuyên từ 2 × 2 m, hiện sai số | Một viên gạch sai khoảng 0,5 m ở cách 7 m |
| Tự nạp homography cũ | Nạp theo từng nguồn, kiểm tra máy bị dịch | Đặt lại điện thoại là số mét sai mà không ai biết |
| Grabber giữ 1 khung cho mọi nguồn | Chỉ cho camera live | File video sẽ bị đọc hết trong vài giây |
| Kết nối lại mỗi 2 giây | Thêm hạn chờ 3–4 giây cho OpenCV | Mặc định bị treo 30 giây |
| FP16 | `quantize=16` | `half` đã lỗi thời |
| Không nói | Nguồn "Mô phỏng" | Kiểm chứng được cảnh báo khi chưa có camera |
| Không nói | GPU chạy `imgsz=960` | Nhận chai, bóng tốt hơn, chậm thêm khoảng 2 ms |
| Không nói (yêu cầu thêm 25/12/2026) | Làm nét hình hiển thị và clip | Nhìn rõ hơn mà không đổi kết quả nhận diện |
| Không nói | Kiểm tra `Origin` | Trang web lạ có thể đọc dữ liệu camera |
| In code từng file trong chat | Ghi thẳng ra file, chạy thử từng chặng | Chat không chạy được code để kiểm tra |
