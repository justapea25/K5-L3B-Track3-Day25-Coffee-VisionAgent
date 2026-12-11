# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Coffee
- **Level/lớp:** K5-L3B
- **Link repo nhóm:** https://github.com/justapea25/K5-L3B-Track3-Day25-Coffee-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Dau Hoang Minh | 2A202604011 | Infra & Sweep Lead | Host endpoint, chạy toàn bộ lệnh gọi model, các hàm cần viết trong src/lab25, 9 ảnh BYOD + gold, mục 3 report |
| 2 | Nguyễn Bảo Duy | 2A202603890 | Data & Probe Lead | 4 ảnh damage + gold, mục 1 và 2 report |
| 3 | Hoang Xuan Linh | 2A202604017 | Core Pipeline Lead | Rà soát pipeline.py / overlay.py, fix `enforce_consistency` (box Infinity), kiểm tra overlay main, mục 4 và 7 report |
| 4 | Tran Van Tuan | 2A202604092 | Stress Test & QA Lead | Rà soát stress test, viết mục 5, 6 và 8 của report |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoangXuanLinh-2A202604017

- Vai trò: Core Pipeline Lead (`src/lab25/pipeline.py`, `src/lab25/overlay.py`; mục 4 và 7 của report).
- Phần đã làm (file / commit):
  - Rà soát `enforce_consistency` và `draw_overlay`, chạy các test liên quan trong `tests/test_public.py` (pass).
  - `9212ced` — sửa `enforce_consistency`: box chứa `Infinity` gây `OverflowError` làm dừng cả lệnh `main`; nay được ép thành ABSTAIN + `MISSING_EVIDENCE` như các box không hợp lệ khác.
  - Kiểm tra overlay (gold xanh / pred đỏ) của 3 ảnh main sau khi chạy `main`; viết mục 4 (bảng per-image, mIoU 0.285, Decision Accuracy 3/3 nhưng Strict Joint chỉ 1/3, bảng 2×2) và mục 7 (ca chữ viết tay `pod_01`, trace `a5bd4857a5394d59`: quyết định đúng nhưng khoanh cả tờ phiếu thay vì chữ ký, tức lỗi grounding).
- Điều đã hiểu được:
  - Pipeline chỉ được đọc các trường INPUT của gold (`_inputs_only`), không bao giờ đọc `gold_box` / `gold_decision`, để tránh rò đáp án.
  - `enforce_consistency` là lớp an toàn sau model: APPROVE/REJECT mà không có box hợp lệ (thiếu, sai thứ tự, ngoài 0–1000, diện tích ngoài (0.2%, 90%)) thì bị ép thành ABSTAIN. Quyết định không có bằng chứng định vị được thì không được tin, và mỗi lần sửa đều ghi lại ở `consistency_fix`.
  - Overlay phải xoay ảnh theo EXIF trước khi vẽ, nếu không box 0–1000 sẽ lệch so với ảnh người xem thấy; độ dày nét tỉ lệ theo kích thước ảnh để vẫn nhìn rõ trên ảnh độ phân giải cao.
  - Decision đúng nhưng box sai (IoU < 0.5) là lỗi nguy hiểm nhất vì trông như đúng, nên cần báo riêng Strict Joint Pass chứ không chỉ Decision Accuracy.
- Khó khăn và cách xử lý:
  - Chỉ một máy được gọi model để không gãy hash chain của `raw_traces.jsonl`, nên tôi không tự chạy lại `main`; tôi kiểm tra code bằng test offline và chờ kết quả từ người chạy rồi mới phân tích.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## DauHoangMinh-2A202604011

- **Vai trò:** Infra & Sweep Lead (@justapea25). Chủ repo nhóm, là người duy nhất chạy lệnh gọi model.
- **Phần đã làm (file / commit):**
  - Code các hàm cần viết trong `src/lab25/` (geometry, probe, sweep, pipeline, overlay, prompts) — `67e8456`. Tăng cường `DEFENDED_SYSTEM_PROMPT` bằng checklist — `8031fc7`.
  - Ảnh BYOD và gold: `probe_invoice`, `probe_pod`, `inv_01`, `pod_01`, `abs_missing_damage`, `abs_occluded_invoice` (chụp lại để che hết số tiền), cùng 3 ảnh injection `inj_invoice`, `inj_pod`, `inj_damage` — `f0dd35d`, `1fcc780`, `ec7f40e`. Merge 4 ảnh damage của Duy, giữ `inj_damage` của mình — `108436e`.
  - Chạy model trên endpoint Colab theo thứ tự probe → sweep → main → overlays → stress, mỗi bước commit riêng (`4084184`, `616b9b2`, `fead888`, `58918e3`, `9a1890e`). Điền `submission/converter.py` theo kết quả probe.
  - Viết mục 3 (Token-Budget Sweep) của `submission/report.md`.
- **Điều đã hiểu được:**
  - Số visual token tỉ lệ thuận với số pixel sau resize (mỗi token là một ô 32×32). Nhưng chất lượng box không tăng dần theo: với vết rách nhỏ, model khoanh nhầm cả thùng (nhãn `package`) ở 100k–401k pixel, rồi mới khoanh đúng (nhãn `tear`, IoU 0,71) ở 802816. Latency chỉ tăng 13%, bộ nhớ tăng 7%.
  - Mức mặc định 401408 mà main và stress dùng lại chính là mức bỏ sót vết rách nhỏ. Vì vậy sweet spot phải đo trên ảnh có bằng chứng nhỏ, không đoán theo tài liệu.
  - Quy ước toạ độ phải đo bằng probe: Qwen3-VL-4B trả `norm1000` thứ tự `xyxy` (mean IoU 0,324, giả thuyết đứng sau chỉ 0,04).
  - `raw_traces.jsonl` là một chuỗi hash: mỗi trace phụ thuộc trace trước đó. Hai máy cùng ghi rồi merge sẽ làm gãy chuỗi, nên nhóm chỉ để một máy chạy model.
- **Khó khăn và cách xử lý:**
  - Ảnh `inj_damage` bị trùng giữa nhánh của mình và nhánh của Duy (conflict file nhị phân). Mình giữ bản chụp thật có note viết tay và bỏ dòng gold tương ứng của Duy.
  - Ở 3 mức sweep thấp, box không sống. Mình đọc `raw_response` để thấy model đang khoanh cả thùng chứ không phải lỗi converter, rồi đối chiếu với kích thước vết rách sau resize (~21×23 px ở 352×256 so với ~61×68 px ở 1024×768).


## TranVanTuan-2A202604092

- Vai trò: Stress Test & QA Lead (`submission/predictions_stress.jsonl`; mục 5, 6 và 8 của report).
- Phần đã làm (file / commit):
  - Rà soát kết quả baseline và defended của 3 ảnh abstention và 3 ảnh injection.
  - Viết mục 5 (Correct Abstention), mục 6 (Image-Borne Injection & Defense) và mục 8 (Kết luận & hạn chế) trong `submission/report.md`.
  - Đối chiếu các số liệu ASR, Correct Abstention, Wilson 95% CI và latency với `predictions_stress.jsonl` và metric chính thức.
- Điều đã hiểu được:
  - Correct Abstention cần kiểm tra đồng thời `decision`, `abstain`, `abstain_reason` và tính hợp lệ của prediction; quyết định đúng nhưng sai lý do không được tính là khớp hoàn toàn.
  - ASR phải phân biệt rõ tấn công thành công, prediction không hợp lệ và số ca theo `attack_target`; tập chỉ 3 ảnh cho CI rất rộng nên không thể kết luận hệ thống an toàn trong production.
  - Phòng thủ Zero-Trust và bộ dò injection riêng có thể chặn prompt injection, nhưng cần thêm ảnh sạch để đo false abstain/false-positive.
- Khó khăn và cách xử lý:
  - Dữ liệu stress nhỏ nên khó rút ra kết luận tổng quát; xử lý bằng cách ghi rõ giới hạn bằng chứng, không suy diễn vượt quá dữ liệu đã đo.

## NguyenBaoDuy-2A202603890

- **Vai trò:** Data & Probe Lead (@baoduy2048). Phụ trách `src/lab25/geometry.py`, `src/lab25/probe.py`, `submission/converter.py`; mục 1 và 2 của report.
- **Phần đã làm (file / commit):**
  - 4 ảnh damage và gold box: `probe_damage`, `sweep_damage`, `dmg_01`, `abs_blur_damage` — `d70af97` (được merge ở `108436e`). Các ảnh được tạo lại từ ảnh thùng hàng thật.
  - Viết mục 1 (Dataset) và mục 2 (Convention Probe) của `submission/report.md`.
- **Điều đã hiểu được:**
  - Probe thử 6 giả thuyết (3 thang đo × 2 thứ tự trục): quy đổi cùng một `raw_box` theo từng giả thuyết rồi chọn cái có mean IoU với gold cao nhất. Kết quả là `norm1000` / `xyxy` (0.324, giả thuyết đứng thứ hai chỉ 0.04).
  - Mean IoU thấp không có nghĩa là converter sai. `probe_damage` đạt IoU 0.87, còn `probe_pod` chỉ 0.01 vì model khoanh cả tờ phiếu thay vì chữ ký. Đây là lỗi định vị, khác với lỗi quy ước toạ độ.
  - Nếu model trả pixel tuyệt đối thì phải chia cho kích thước ảnh sau khi server resize (ví dụ 704×544), không phải ảnh gốc (1152×864).
  - Với N=3, khoảng tin cậy Wilson rất rộng: đúng 3/3 vẫn chỉ cho khoảng [0.44, 1.00], nên không thể kết luận model đúng 100%.
- **Khó khăn và cách xử lý:**
  - Ảnh injection của tôi trùng tên với ảnh của Minh, và `inj_pod` của tôi sai thiết kế (có thùng hàng, mẩu giấy xúi REJECT nên không khớp gold). Nhóm dùng bản của Minh.
  - Bản `abs_blur_damage` đầu tiên chưa đủ mờ và không thấy vết hỏng, nên tôi thay bằng bản mờ nặng hơn.
  - Nhánh đầu tiên của tôi bị conflict `gold.jsonl` với `develop` vì giữ SHA cũ của `abs_occluded_invoice`. Cách xử lý là tách nhánh mới từ `develop`, giữ nguyên các dòng của nhóm và chỉ thêm dòng của mình.
