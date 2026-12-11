# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** TODO (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** TODO (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** TODO

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Dau Hoang Minh | 2A202604011 | Infra & Sweep Lead | Host endpoint, chạy toàn bộ lệnh gọi model, code TODO trong src/lab25, 9 ảnh BYOD + gold, mục 3 report |
| 2 | TODO | TODO | Data & Probe Lead | TODO |
| 3 | TODO | TODO | Core Pipeline Lead | TODO |
| 4 | TODO | TODO | Stress Test & QA Lead | TODO |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## DauHoangMinh-2A202604011

- **Vai trò:** Infra & Sweep Lead (@justapea25). Chủ repo nhóm, là người duy nhất chạy lệnh gọi model.
- **Phần đã làm (file / commit):**
  - Code các hàm TODO trong `src/lab25/` (geometry, probe, sweep, pipeline, overlay, prompts) — `67e8456`. Tăng cường `DEFENDED_SYSTEM_PROMPT` bằng checklist — `8031fc7`.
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
