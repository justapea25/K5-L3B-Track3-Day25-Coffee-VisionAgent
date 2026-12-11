# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** TODO (khớp `group_name` trong group_info.json)  
**Model & hạ tầng:** TODO (vd: `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4, Colab T4, ngrok)  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Dau Hoang Minh | 2A202604011 | Infra & Sweep Lead | Host endpoint, chạy toàn bộ lệnh gọi model (probe/sweep/main/stress), code TODO trong src/lab25, 8 ảnh BYOD + gold, mục 3 |
| TODO | TODO | Data & Probe Lead | TODO |
| TODO | TODO | Core Pipeline Lead | TODO |
| TODO | TODO | Stress Test & QA Lead | TODO |

## 1. Dataset (BYOD)

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

TODO: raw_box vs gold_box của 3 ảnh probe, bảng mean IoU của các giả thuyết (scale × order),
kết luận inferred_scale / inferred_order và vì sao.

## 3. Token-Budget Sweep

Ảnh `sweep_damage` (1152×864): thùng carton chụp xa, vết rách nhỏ ở góc dưới phải (gold `[608, 732, 668, 820]`, chiếm khoảng 0,5% diện tích ảnh).
Cả 4 lần gọi dùng cùng ảnh, cùng prompt (`prompt_sha256 = 006792c4…`), chỉ đổi `max_pixels`. Telemetry lấy từ server Colab (T4).

| max_pixels | ảnh sau resize | visual_tokens | latency_ms (server) | peak_memory_mb | pred_box_norm1000 | label model trả | IoU | survived | trace_id |
|---|---|---|---|---|---|---|---|---|---|
| 100352 | 352×256 | 88 | 3355.4 | 2883.5 | [335, 377, 702, 829] | `package` | 0.0318 | ✗ | 8ee39d2b92874400 |
| 200704 | 512×384 | 192 | 3386.1 | 2911.7 | [332, 379, 703, 825] | `package` | 0.0319 | ✗ | e18b7b3f602841bc |
| 401408 | 704×544 | 374 | 3826.3 | 2959.7 | [333, 380, 703, 827] | `package` | 0.0319 | ✗ | 4bb0f878979e4e50 |
| 802816 | 1024×768 | 768 | 3800.0 | 3086.4 | [597, 728, 673, 814] | `tear` | 0.7135 | ✓ | f686cb1dfa6f4e80 |

**Nhận xét:**
- **Visual tokens** tăng gần tuyến tính theo `max_pixels` (88 → 768, ×8,7 khi pixel ×8). Mỗi token ứng với một ô 32×32 sau resize (patch 16 × merge 2), ví dụ 1024×768 / 32² = 768.
- **Latency** gần như không đổi: 3355 → 3800 ms (+13%) dù số token gấp gần 9 lần. Với 1 ảnh và câu trả lời ngắn (~40 token), thời gian chủ yếu nằm ở phần sinh chữ và overhead của server, không nằm ở việc mã hoá ảnh. Mức 401408 chậm hơn 802816 một chút (3826 so với 3800 ms); đây là nhiễu do mỗi mức chỉ đo 1 lần.
- **Bộ nhớ** tăng ít: 2884 → 3086 MB (+7%), vẫn xa giới hạn 15 GB của T4. Lần chạy này không bị OOM ở 802816.
- **Chất lượng box đổi theo kiểu bậc thang, không tăng dần.** Ở 3 mức thấp, model không nhìn ra vết rách: `raw_response` gắn nhãn `package` và khoanh nguyên mặt thùng, box gần như giống hệt nhau (IoU ≈ 0,03). Ở 802816, vết rách chiếm khoảng 61×68 px sau resize (so với chỉ ~21×23 px ở 352×256), model chuyển sang nhãn `tear` và khoanh đúng chỗ (IoU 0,71).

**Sweet spot: `max_pixels = 802816`.** Đây là mức thấp nhất mà box hư hại còn sống (IoU ≥ 0,5), và là cấu hình nhóm khuyến nghị cho ảnh có bằng chứng nhỏ. Cái giá phải trả nhỏ: +13% latency, +7% bộ nhớ so với mức thấp nhất.

**Giới hạn:**
- Ảnh gốc chỉ khoảng 995k pixel, nên 802816 đã gần độ phân giải gốc. Nhóm không đo được mức cao hơn có cải thiện thêm hay không.
- Mỗi mức chỉ chạy 1 lần trên 1 ảnh, nên latency chỉ mang tính minh hoạ, và ngưỡng "sống" có thể nằm đâu đó giữa 401408 và 802816.
- Main và stress không gửi `max_pixels`, nên các prediction đó chạy ở mặc định của notebook (401408). Theo bảng này, đó đúng là mức mà vết rách nhỏ bị bỏ sót. Main vẫn ổn với `dmg_01` vì vùng hư hại ở đó lớn (IoU 0,839), nhưng bằng chứng nhỏ như chữ ký POD hay một dòng trên hoá đơn có nguy cơ bị ảnh hưởng (xem mục 4 và 7).

## 4. Region IoU & Decision Accuracy

TODO: bảng per-image (IoU, IoU@0.5, decision, gold, strict joint) cho damage / pod / invoice;
báo riêng mIoU, IoU@0.5, Decision Accuracy và Strict Joint Pass (kèm 95% Wilson CI).
Tuỳ chọn — bảng 2×2 (đếm số ảnh main), ô "decision đúng nhưng bằng chứng sai" là lỗi nguy hiểm nhất vì nhìn như đúng (TODO: thay tên ô bằng số ảnh, xoá chữ TODO khi điền):
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | **đúng quyết định, sai bằng chứng** |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

TODO: chọn 1 ca liên quan chữ viết tay và GHI RÕ image_id cùng trace_id của nó (vd `inv_01`; ảnh này phải có
has_handwriting=true trong gold.jsonl). Đính kèm overlay `overlays/<image_id>.png` (vd `![](overlays/inv_01.png)`);
TA sẽ đối chiếu với overlay do script chấm tự vẽ. Mô tả bằng lời: gold box ở đâu, pred box ở đâu, model đọc ra gì.
Phân tích nguyên nhân gốc: lỗi độ phân giải / lỗi ngôn ngữ (đọc sai) / lỗi grounding (khoanh lệch), có bằng chứng
(raw_response, thử lại với max_pixels cao hơn, crop...). Nếu các ca đã kiểm tra đều thành công, báo cáo trung thực
kết quả và giới hạn mẫu thử; không tạo hoặc bịa lỗi. Phân tích ca thành công có bằng chứng vẫn đáp ứng mục này.
Main không có cờ `max_pixels`; dùng bảng sweep và `raw_response`, không sửa CLI để chạy lại.

## 8. Kết luận & hạn chế

TODO
