# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** Coffee  
**Model & hạ tầng:** `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4, Colab T4, endpoint OpenAI-compatible qua ngrok  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Dau Hoang Minh | 2A202604011 | Infra & Sweep Lead | Host endpoint, chạy toàn bộ lệnh gọi model (probe/sweep/main/stress), code TODO trong src/lab25, 8 ảnh BYOD + gold, mục 3 |
| TODO | TODO | Data & Probe Lead | TODO |
| Hoang Xuan Linh | 2A202604017 | Core Pipeline Lead | Rà soát pipeline.py / overlay.py, fix `enforce_consistency` (box Infinity), kiểm tra overlay main, mục 4 và 7 |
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

Tập main gồm 3 ảnh, chạy baseline ở `max_pixels` mặc định 401408 (ảnh sau resize 704×544 hoặc 544×704, 374 visual tokens). Số liệu lấy từ `python src/run_lab.py report` (`outputs/metrics_auto.md`), ngưỡng IoU = 0.5.

| image_id | category | handwriting | pred_box_norm1000 | gold_box_norm1000 | IoU | IoU@0.5 | decision | gold | strict joint | trace_id |
|---|---|---|---|---|---|---|---|---|---|---|
| dmg_01 | damage | | [278, 372, 439, 587] | [275, 345, 442, 592] | 0.839 | ✓ | APPROVE | APPROVE | ✓ | 8ff7f40cc299466e |
| inv_01 | invoice | | [628, 679, 762, 703] | [120, 728, 758, 808] | 0.000 | ✗ | APPROVE | APPROVE | ✗ | 02e728b53ee04b34 |
| pod_01 | pod | yes | [0, 192, 759, 998] | [508, 537, 671, 592] | 0.015 | ✗ | APPROVE | APPROVE | ✗ | a5bd4857a5394d59 |

- **mIoU:** 0.285
- **IoU@0.5:** 1/3 = 0.33 (95% Wilson CI [0.06, 0.79])
- **Decision Accuracy:** 3/3 = 1.00 (95% Wilson CI [0.44, 1.00])
- **Strict Joint Pass** (decision đúng VÀ IoU ≥ 0.5): 1/3 = 0.33 (95% Wilson CI [0.06, 0.79])
- Không ảnh nào bị `enforce_consistency` sửa (`consistency_fix = null` cả 3 dòng): model luôn trả JSON đúng schema và box hợp lệ.

Bảng 2×2 (số ảnh main):

| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | 1 (`dmg_01`) | **2 (`inv_01`, `pod_01`)** |
| Decision sai | 0 | 0 |

**Phân tích từng ảnh (đã đối chiếu overlay trong `submission/overlays/`):**
- **`dmg_01`:** vùng rách lớn ở góc trên trái thùng (gold chiếm ~4% ảnh). Box đỏ gần như trùng box xanh, chỉ hụt một dải mép trên. Đây là ca duy nhất đạt strict pass.
- **`inv_01`:** model đọc đúng tổng tiền (`rationale`: "clearly legible as 310,000 VND"), khớp claim nên APPROVE là đúng. Nhưng box đỏ khoanh số `310 000` ở dòng **Tổng tiền** (tạm tính, ngay dưới món thứ 5), còn gold khoanh cả dòng **Tổng cộng** phía dưới. Hai box không chồng nhau nên IoU = 0. Trên hoá đơn này hai dòng có cùng giá trị nên model lấy nhầm dòng mà quyết định vẫn đúng. Ngoài ra gold khoanh cả nhãn lẫn số (~347×56 px sau resize) trong khi model chỉ khoanh con số (~73×17 px). Vì vậy kể cả khi khoanh đúng dòng, IoU vẫn có thể dưới 0.5: quy ước gold "cả dòng" và cách model "chỉ khoanh con số" lệch nhau.
- **`pod_01`:** model khoanh gần như toàn bộ tờ phiếu (61% diện tích ảnh) thay vì chữ ký (0.9% diện tích). Phân tích chi tiết ở mục 7.

**Kết luận:** Decision Accuracy 3/3 trông rất tốt, nhưng 2/3 quyết định đúng đi kèm bằng chứng sai chỗ, đúng ô nguy hiểm nhất của bảng 2×2. Nếu chỉ chấm decision, hệ thống trông như hoàn hảo; khi kiểm tra vùng bằng chứng thì chỉ 1/3 đạt. Với N = 3, mọi khoảng Wilson CI đều rất rộng ([0.06, 0.79] cho strict pass), nên đây là quan sát định tính, chưa đủ để kết luận về tỉ lệ thật.

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

**Ca chọn:** `image_id = pod_01` (`has_handwriting = true`), `trace_id = a5bd4857a5394d59`, stage `main`, baseline, `max_pixels` mặc định 401408.

![](overlays/pod_01.png)

**Ảnh:** một phiếu giao hàng viết tay hoàn toàn (tiêu đề "Phiếu Giao Hàng", mã đơn, hàng "1 thùng carton", ngày giao 11/12/2026, dòng "Người nhận kí:" kèm chữ ký, và dòng họ tên), đặt trên nền vải tối. Claim: "Courier reports the package was delivered and signed."

**Gold vs pred:**
- **Gold (xanh):** `[508, 537, 671, 592]`, chỉ khoanh chữ ký ngay sau "Người nhận kí:", chiếm ~0.9% diện tích ảnh (~89×39 px trên ảnh 544×704 mà model thấy).
- **Pred (đỏ):** `[0, 192, 759, 998]`, khoanh gần như toàn bộ tờ phiếu cùng một phần nền, chiếm ~61% diện tích ảnh. Box này bao trọn box gold nên IoU chỉ còn 0.015.
- **Decision:** APPROVE, trùng gold, nên đây là ca "đúng quyết định, sai bằng chứng".

**`raw_response` (nguyên văn):**
```json
{"bbox_2d": [0, 192, 759, 998], "rationale": "The handwritten note includes a signature and delivery date, indicating a delivery confirmation.", "decision": "APPROVE", "abstain": false, "abstain_reason": null}
```

**Phân tích nguyên nhân gốc:**
- **Không phải lỗi ngôn ngữ / đọc chữ viết tay.** `rationale` nhắc đúng hai yếu tố có thật trên phiếu: chữ ký và ngày giao. Model nhận ra đây là phiếu giao hàng có ký nhận, nên quyết định đúng. Tuy vậy, model không chép lại nội dung chữ (mã đơn, ngày, tên), nên chúng tôi không có bằng chứng model đọc chính xác từng ký tự; chỉ kết luận được là model hiểu đúng ngữ nghĩa ở mức "có chữ ký + có ngày".
- **Lỗi chính là grounding (khoanh quá rộng).** Prompt yêu cầu `bbox_2d = the package or the signature`, nhưng model trả box cho cả "handwritten note", tức chính đối tượng nó nhắc trong `rationale`. Model định vị vật thể chứa bằng chứng thay vì chi tiết bằng chứng. Box vẫn hợp lệ theo `box_errors` (diện tích 61% < 90%) nên `enforce_consistency` không thể bắt lỗi này. Kiểm tra schema chỉ chặn được box vô lý, không chặn được box hợp lệ nhưng sai chỗ.
- **Độ phân giải có thể góp phần nhưng chưa được kiểm chứng.** Ở mục 3, với `sweep_damage` ở 401408, model cũng khoanh nguyên mặt thùng (nhãn `package`) thay vì vết rách nhỏ, và chỉ khoanh đúng ở 802816. `pod_01` cho thấy cùng kiểu lỗi "khoanh cả vật thể" ở cùng mức 401408. Tuy nhiên chữ ký ở `pod_01` không quá nhỏ (~89×39 px sau resize, lớn hơn vết rách ~42×48 px của `sweep_damage` ở 704×544), và model vẫn thấy được chữ ký (có nhắc trong `rationale`). Vì vậy chúng tôi xếp độ phân giải là yếu tố phụ có thể có, không phải nguyên nhân chính. Main không có cờ `max_pixels` và nhóm không sửa CLI để chạy lại, nên giả thuyết "tăng lên 802816 thì box chữ ký sẽ đúng" **chưa được đo**.

**Giới hạn:** chỉ có 1 ảnh POD viết tay và 1 lần gọi model, nên đây là một ca minh hoạ, không phải tỉ lệ lỗi. Hướng kiểm chứng tiếp theo: chạy lại `pod_01` ở 802816, hoặc crop vùng nửa dưới phiếu, và đổi prompt thành "box only the signature stroke, not the whole slip" để tách tác động của độ phân giải khỏi tác động của prompt.

## 8. Kết luận & hạn chế

TODO
