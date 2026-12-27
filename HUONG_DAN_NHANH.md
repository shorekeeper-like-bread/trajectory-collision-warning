# Hướng dẫn nhanh: Cảnh báo va chạm sớm

Phần mềm nhìn qua camera đặt trên cao, đoán hướng đi của người, xe, đồ vật trong vài giây tới và hú còi trước khi hai bên cắt mặt nhau.

> **Đây là công cụ hỗ trợ và thử nghiệm.** Không dùng thay cho cảm biến, rào chắn hay thiết bị an toàn đã được chứng nhận.

## 1. Cài đặt (làm một lần)

1. Cài **Python 3.12 bản 64-bit** từ <https://www.python.org/downloads/release/python-31210/> (file "Windows installer (64-bit)"). Khi cài nhớ tích **Add python.exe to PATH**.
2. Bấm đúp **`setup.bat`** rồi đợi dòng "CÀI ĐẶT XONG". Máy có card NVIDIA tải khoảng 3 GB, máy không có tải khoảng 0,3 GB. Mạng nhanh mất chừng 10 phút.
3. Nếu bị rớt mạng giữa chừng, bấm đúp `setup.bat` lại, phần nào xong rồi sẽ được bỏ qua.

## 2. Chạy

Bấm đúp **`run.bat`**. Trình duyệt tự mở `http://127.0.0.1:8000` (nếu cổng 8000 đang có phần mềm khác dùng thì là 8001, 8002… và địa chỉ đúng hiện trong cửa sổ đen). Giữ cửa sổ đen mở; muốn tắt thì đóng nó hoặc bấm Ctrl+C.

**Thử ngay khi chưa có camera:** bấm **Chạy thử mô phỏng**. Trên hình có ghi cảnh nào phải báo động, cảnh nào phải im lặng. Hết một vòng (khoảng 1 phút) thì còi vẫn kêu nhưng nhật ký không ghi thêm.

**Nếu thấy dải vàng "Trình duyệt đang chặn âm thanh", bấm vào đó.** Chưa bấm thì còi không kêu được.

## 3. Nối điện thoại

Điện thoại và máy tính phải chung một Wi-Fi.

| App | Cách làm | Gõ vào ô địa chỉ |
|---|---|---|
| **IP Webcam** (Android) | Mở app, kéo xuống cuối, bấm **Start server**. Địa chỉ hiện ở đáy màn hình | `192.168.1.5:8080` |
| **DroidCam** (Android, iPhone) | Mở app, xem dòng **WiFi IP**. Bản miễn phí giới hạn 640×480 | `192.168.1.5:4747` |
| Camera an ninh | Lấy link RTSP trong phần cài đặt camera | `rtsp://tên:mật_khẩu@192.168.1.9:554/...` |

Thay `192.168.1.5` bằng số trên điện thoại của bạn, bấm **Wi-Fi** → **Kết nối**. Mất sóng thì phần mềm tự nối lại.

**Dùng cáp USB hoặc webcam:** bấm **USB** → **Quét camera** → chọn camera. DroidCam qua cáp cần cài thêm DroidCam Client trên máy tính.

**Dùng file video:** bấm **File video** → **Thêm video** → **Phát**. Có thể thử bằng bộ dữ liệu ETH/UCY, Stanford Drone Dataset hoặc clip ngã tư tự quay. Nhớ xem giấy phép của từng bộ. Clip nhìn thẳng từ trên xuống có thể nhận ra người kém, nên thử clip quay chéo trước.

## 4. Đặt điện thoại

- Cao **2 đến 2,5 m**, ví dụ trên nóc tủ hoặc giá treo, kẹp thật chắc.
- Chúi xuống khoảng **20 đến 25 độ**, xoay ngang, ống kính 1x.
- Người đi trong vùng thử phải hiện **trọn từ đầu đến chân**. Phần mềm tính vị trí từ bàn chân, còn chiều cao người giúp nó đoán góc máy.
- Vùng tốt nhất cách máy khoảng 2,5 đến 7 m, đủ sáng.

## 5. Căn mặt sàn trong 30 giây

Chưa căn thì phần mềm chạy **Chế độ Test Nhanh**: tự đoán góc máy, số mét chỉ là ước chừng (có dấu ≈). Căn sàn thì cảnh báo chính xác hơn nhiều.

1. Dán 4 miếng băng dính thành **hình chữ nhật từ 2 × 2 m trở lên**. Sàn gạch thì đếm gạch, ví dụ 4 × 4 viên 50 cm. Đừng dùng một viên gạch: ở cách 7 m sẽ sai khoảng nửa mét.
2. Bấm **Căn chỉnh 4 điểm sàn**. Hình đứng lại, bấm vào 4 góc, thứ tự nào cũng được. Có kính lúp để bấm cho trúng.
3. Nhập số mét của cạnh **Rộng** và **Dài** ghi trên hình.
4. Nhìn lưới xanh: trùng với vân gạch là đúng. Bấm **Lưu**.

Phần mềm nhớ cho từng camera. Nếu điện thoại bị xê dịch, nó sẽ nhắc căn lại.

## 6. Tự thử cảnh báo

**Một mình:** đi thẳng và lăn một quả bóng to cắt ngang trước mặt mình. Bóng phải lăn **trên sàn**. Chai cũng được nhưng khó nhận ra hơn bóng.

**Hai người:** đi từ hai phía cắt mặt nhau, bước bình thường. Cả hai cần có mặt trong hình ít nhất 2 giây trước khi gặp nhau.

Khi sắp va chạm: hai bên chuyển đỏ, có dấu X và số giây đếm ngược, còi hú, nhật ký thêm một dòng. Khoảng 7 giây sau bấm vào dòng đó để xem lại clip 10 giây.

Báo hơi nhiều thì giảm **Khoảng cách an toàn**. Muốn báo sớm hơn thì tăng **Ngưỡng báo động**. Chỉnh rối quá thì bấm **Khôi phục mặc định**.

**Hình nhìn mờ:** trong nhóm **Hình ảnh**, kéo **Mức làm nét** lên; thấy hình bị gắt hoặc sạn thì kéo xuống hoặc bỏ tích **Làm nét hình camera**. Phần này chỉ đổi hình bạn xem và clip, không giúp nhận người chính xác hơn. Nó cũng không cứu được hình mất nét: lau ống kính và chạm vào màn hình điện thoại để lấy nét lại.

## 7. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Không kết nối được tới điện thoại | Kiểm tra chung Wi-Fi, app đã bấm Start, gõ đúng số. Thử mở địa chỉ đó bằng trình duyệt trên máy tính. Wi-Fi khách sạn, trường học hay chặn các máy thấy nhau |
| Không mở được camera USB | Tắt Zoom, Zalo, Teams rồi quét lại |
| "Không thấy chân của người" | Đặt máy cao hơn hoặc lùi xa hơn |
| Đối tượng màu xám | Phần mềm chưa đủ chắc nên không báo động cho vật đó: mới thấy, quá xa hoặc bị che |
| Không nhận ra xe | Tích ô **Xe cộ** |
| Lỡ đóng tab, còi có kêu không? | Có. Nếu trang không kêu được thì máy tự kêu ra loa sau khoảng 0,3 giây. Cửa sổ đen phải còn mở, và loa không được tắt tiếng |
| Còi không kêu | Bấm vào dải vàng, kiểm tra ô **Còi báo động** và loa máy tính |
| Máy xử lý dưới 8 khung/giây | Tắt bớt chương trình khác, bỏ tích **Làm nét hình camera**, giảm độ phân giải trong app điện thoại |
| `setup.bat` báo lỗi | Chụp màn hình dòng lỗi. Mạng rớt là lý do thường gặp nhất, cứ chạy lại |

Nhật ký kỹ thuật nằm ở `logs\app.log`.

## 8. Điều cần biết

- Đang nối camera trực tiếp thì phần mềm giữ cho máy không tự ngủ và không tự tắt màn hình. Gập máy hoặc bấm nút nguồn thì máy vẫn ngủ, nên hãy để mở nắp và cắm sạc.
- Dòng "Đang nạp mô hình nhận diện" còn hiện thì **chưa có cảnh báo**, dù đã thấy hình.
- Vật không nằm trên sàn (chai trên bàn, balo đang đeo) có vị trí sai trên radar. Đồ đang cầm hoặc đeo trên người thì phần mềm bỏ qua.
- Mô hình đi kèm không biết **xe nâng**. Dùng trong kho cần thay mô hình riêng: đặt file `.pt` vào `models\`, tên lớp là `forklift`, rồi sửa mục `model` trong `config\settings.json`. Chỉ dùng file `.pt` từ nguồn tin cậy, vì mở file đó cũng là chạy mã của người làm ra nó.
- Hình ảnh chỉ xử lý trên máy bạn, không gửi đi đâu. Clip nằm trong thư mục `alerts` và không tự xoá; khi ổ đĩa còn dưới 1 GB thì ngừng lưu thêm.
- Quay nơi có người khác thì nên báo cho họ biết và theo quy định nơi đó.
