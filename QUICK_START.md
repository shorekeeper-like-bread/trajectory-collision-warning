# Quick start

The software watches through a camera mounted up high, predicts where people, vehicles and objects will be in the next few seconds, and sounds a siren before two paths cross.

> **This is a support and research tool.** Do not use it in place of certified sensors, barriers or safety equipment.

The interface is in Vietnamese. Labels are written below as they appear on screen, with the English meaning in brackets.

## 1. Install (once)

1. Install **64-bit Python 3.12** from <https://www.python.org/downloads/release/python-31210/> ("Windows installer (64-bit)"). Tick **Add python.exe to PATH**.
2. Double-click **`setup.bat`** and wait for the line "CÀI ĐẶT XONG" (Installed). The download is about 3 GB with an NVIDIA card and about 0.3 GB without one. On a fast connection it takes about 10 minutes.
3. If the connection drops, double-click `setup.bat` again. Finished parts are skipped.

## 2. Run

Double-click **`run.bat`**. The browser opens `http://127.0.0.1:8000`. If another program uses port 8000, it will be 8001, 8002 and so on, and the right address is in the black window. Keep that window open. To stop, close it or press Ctrl+C.

**To try it without a camera,** press **Chạy thử mô phỏng** (Run the simulation). The picture says which scenes should raise an alarm and which should stay silent. After one round (about 1 minute) the siren still sounds but the log no longer grows.

**If you see a yellow bar saying "Trình duyệt đang chặn âm thanh" (The browser is blocking sound), click it.** The siren cannot sound until you do.

## 3. Connect a phone

The phone and the computer must be on the same Wi-Fi.

| App | What to do | What to type in the address box |
|---|---|---|
| **IP Webcam** (Android) | Open the app, scroll to the bottom and press **Start server**. The address appears at the bottom of the screen | `192.168.1.5:8080` |
| **DroidCam** (Android, iPhone) | Open the app and read the **WiFi IP** line. The free version is limited to 640×480 | `192.168.1.5:4747` |
| Security camera | Find the RTSP link in the camera settings | `rtsp://user:password@192.168.1.9:554/...` |

Replace `192.168.1.5` with the number on your phone, then press **Wi-Fi** → **Kết nối** (Connect). The software reconnects by itself when the signal drops.

**USB cable or webcam:** press **USB** → **Quét camera** (Scan for cameras) → choose one. DroidCam over a cable also needs DroidCam Client on the computer.

**Video file:** press **File video** → **Thêm video** (Add video) → **Phát** (Play). You can use the ETH/UCY sets, the Stanford Drone Dataset or your own clip of a crossing. Check the license of each set. People are harder to recognise in clips filmed straight from above, so start with clips filmed at an angle.

## 4. Place the phone

- **2 to 2.5 m** high, for example on top of a cupboard or on a shelf bracket, clamped firmly.
- Tilted down about **20 to 25 degrees**, in landscape, with the 1x lens.
- People in the test area must be visible **from head to foot**. The software works out positions from the feet, and uses body height to estimate the camera angle.
- The best area is about 2.5 to 7 m from the camera, with enough light.

## 5. Calibrate the floor in 30 seconds

Without calibration the software runs in **Chế độ Test Nhanh** (Quick test mode): it guesses the camera angle, and distances are only estimates (marked ≈). Calibration makes the warnings much more accurate.

1. Put 4 pieces of tape on the floor in **a rectangle of at least 2 × 2 m**. On a tiled floor, count tiles, for example 4 × 4 tiles of 50 cm. Do not use a single tile: at 7 m the error would be about half a metre.
2. Press **Căn chỉnh 4 điểm sàn** (Calibrate 4 floor points). The picture freezes. Click the 4 corners in any order. A magnifier helps you hit them.
3. Enter the length in metres of the **Rộng** (Width) and **Dài** (Length) sides shown on the picture.
4. Look at the green grid. If it lines up with the tiles, it is right. Press **Lưu** (Save).

The calibration is remembered for each camera. If the phone moves, the software asks you to calibrate again.

## 6. Test the warning

**Alone:** walk straight ahead and roll a large ball across your path. The ball must roll **on the floor**. A bottle also works but is harder to recognise.

**Two people:** walk from two sides so that your paths cross, at a normal pace. Both of you must be in the picture for at least 2 seconds before you meet.

When a collision is near, both turn red, an X and a countdown appear, the siren sounds and the log gets a new line. After about 7 seconds, click that line to replay a 10-second clip.

If there are too many warnings, lower **Khoảng cách an toàn** (Safe distance). For earlier warnings, raise **Ngưỡng báo động** (Alarm threshold). If the settings become confusing, press **Khôi phục mặc định** (Restore defaults).

**The picture looks blurred:** in the **Hình ảnh** (Picture) group, raise **Mức làm nét** (Sharpness). If it looks harsh or grainy, lower it or untick **Làm nét hình camera** (Sharpen the camera picture). This only changes what you see and the clips. It does not improve detection and cannot rescue a picture that is out of focus: wipe the lens and tap the phone screen to focus.

## 7. Troubleshooting

| Problem | What to do |
|---|---|
| Cannot connect to the phone | Check that both use the same Wi-Fi, that the app is started and that the number is right. Try the address in a browser on the computer. Hotel and school Wi-Fi often stops devices from seeing each other |
| Cannot open the USB camera | Close Zoom, Zalo and Teams, then scan again |
| "Không thấy chân của người" (Feet not visible) | Mount the camera higher or further away |
| An object is grey | The software is not sure enough, so it does not raise alarms for it: it has just appeared, is too far away or is hidden |
| Vehicles are not detected | Tick **Xe cộ** (Vehicles) |
| Does the siren still sound if I close the tab? | Yes. If the page cannot play it, the computer plays it through the speakers about 0.3 seconds later. The black window must stay open and the speakers must not be muted |
| No siren | Click the yellow bar, then check **Còi báo động** (Siren) and the speakers |
| Fewer than 8 frames per second | Close other programs, untick **Làm nét hình camera**, lower the resolution in the phone app |
| `setup.bat` reports an error | Take a screenshot of the error. A dropped connection is the most common cause, so run it again |

The technical log is `logs\app.log`.

## 8. Good to know

- While a live camera is connected, the software keeps the computer awake and the screen on. Closing the lid or pressing the power button still puts it to sleep, so leave the lid open and the charger connected.
- While the line "Đang nạp mô hình nhận diện" (Loading the detection model) is showing, there are **no warnings yet**, even if you can see the picture.
- Things that are not on the floor (a bottle on a table, a backpack being worn) appear in the wrong place on the radar. Objects that a person holds or wears are ignored.
- The included model does not know **forklifts**. A warehouse needs its own model: put the `.pt` file in `models\`, name the class `forklift`, and change `model` in `config\settings.json`. Use `.pt` files only from sources you trust, because opening one also runs code written by its author.
- Pictures are processed on your machine only. Clips are kept in the `alerts` folder and are not deleted automatically. Saving stops when less than 1 GB of disk space is left.
- If other people are in view, tell them and follow the local rules.
