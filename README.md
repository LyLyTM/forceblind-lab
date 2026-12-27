# forceblind-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế
**world model fine-tune trên log có lực ngoài không ghi lại thì mất
cảm lực**: model học coi chuyển động bị kéo là của chính robot — lấy
cảm hứng từ paper *Fine-Tuning World Models Without Losing Their
Sense of External Forces* (arXiv:2612.38820, nộp 23/12/2026,
https://arxiv.org/abs/2612.38820).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập robot Unitree G1, simulator, hay số liệu của tác
> giả (fine-tune trên walk bị kéo tay không ghi lực: phát hiện 2% lực
> kéo 20N so 98% khi fine-tune không kéo; prediction error cải thiện
> cả hai trường hợp; kéo chỉ trong 2% walk cũng thiệt hại gần như
> vậy; đưa ước lượng lực của model gốc vào fine-tuning như input phụ
> đặt 0 khi dùng thì phát hiện 100%, kể cả mòn khớp, nơi giấu lực chỉ
> còn 14%). Lab tự hình thức hoá câu hỏi ở quy mô nhỏ nhất giải được
> exact: **lực ẩn bị hấp thụ vào hệ số nào, vì sao tỉ lệ nhiễm nhỏ
> vẫn đủ hại, và cách sửa nào khôi phục cảm lực mà vẫn học được mòn
> khớp?**

## Mô hình

- Một bước động học 1D: `delta = u + f + w + eps`, với `u ∈ {-1, 1}`
  lệnh motor đã ghi, `f ∈ {0, 2}` lực ngoài (tỉ lệ nhiễm `q` trong
  dữ liệu fine-tune), `w` độ trôi do mòn khớp cần học, `eps` nhiễu
  `{-1/2, 0, 1/2}` xác suất `(1/4, 1/2, 1/4)`, và `s ∈ {0, 1}` một
  tín hiệu trạng thái đã ghi (tư thế/pha dáng đi) với
  `P(s=1|f=0) = p0`, `P(s=1|f=2) = p1` — `s` có thể tiết lộ `f`.
- World model là bộ dự đoán tuyến tính trên các feature đã ghi, huấn
  luyện bằng OLS/ridge exact. Cảm lực khi triển khai là phần dư
  `delta - pred`: **độ nhạy** = độ dịch phần dư trung bình trên một
  đơn vị lực (1 = cảm đầy đủ), ngưỡng `|phần dư| > 3/4` cho tỉ lệ
  phát hiện/báo động giả.
- Chính sách so sánh: model gốc, fine-tune ngây thơ, fine-tune sạch,
  bỏ feature cue, ghi lực oracle vào log (input đặt 0 khi triển
  khai), và **ước lượng lực làm input phụ** (`g = f + eps` khi
  fine-tune, đặt `g = 0` khi dùng — đúng cơ chế paper đề xuất).
  Thiết kế suy biến (cue hằng, lực cộng tuyến với cue) được giải
  bằng nghiệm min-norm exact.

## Phát hiện chính (số exact từ `benchmarks/run.py`, 10 bảng, <1 giây)

- **MSE cải thiện trong khi cảm lực sụp — kiểm tra thường không
  thấy:** cue hoàn hảo (`p0=0, p1=1`), `q=1/2`: fine-tune ngây thơ
  học `beta = 2` đúng bằng lực kéo, train MSE `2,1250 → 0,1250`
  (chỉ còn nhiễu) nhưng độ nhạy `1 → 0`, phát hiện `1 → 0`, báo
  động giả vẫn 0. Census 40 ô (q × cue × mòn): MSE cải thiện ở
  **40/40** ô, trong đó 10 ô (mọi ô cue hoàn hảo) độ nhạy < 0,1.
- **Nhiễm 2% hại bằng nhiễm 50% — và đây là số học, không phải hiện
  tượng lạ:** cue hoàn hảo thì `beta = 2` với **mọi** `q ∈ (0, 1)`,
  kể cả `q = 1/50`, vì cue hiếm nhưng tiết lộ hoàn hảo nhận hệ số
  đầy đủ bất kể tần suất. Độ nhạy và phát hiện đều đúng 0 ở mọi q;
  chỉ mức cải thiện MSE là nhỏ đi (0,2050 → 0,1250 ở q=1/50).
- **Mức hại = mức cue tiết lộ lực:** `q=1/2`, cue `(p0,p1)` từ
  `(0,1)` tới `(1/2,1/2)`: beta `2 → 3/2 → 1 → 1/2 → 0`, độ nhạy
  `0 → 0,4375 → 0,7500 → 0,9375 → 1`. Cue không thông tin thì
  không hại; cue càng giống nhãn lực càng bị model dùng thay lực.
- **Bỏ cue giữ độ nhạy nhưng không giữ phát hiện:** model chỉ
  `(u, hằng số)` có độ nhạy đúng 1, nhưng hằng số hấp thụ lực kéo
  trung bình (`c = 1` ở q=1/2) nên ngưỡng đối xứng cho phát hiện
  0,7500 và báo động giả 0,7500. Độ nhạy ≠ phát hiện: độ lệch
  (offset) giết ngưỡng dù hệ số đúng.
- **Ghi lực vào log chưa đủ nếu vẫn giữ cue:** oracle force với cue
  hoàn hảo thì `f = 2s` cộng tuyến exact; nghiệm min-norm chia tín
  dụng `beta = 2/5, delta = 4/5`, đặt input lực về 0 khi triển khai
  chỉ còn độ nhạy 0,8000. Phải phạt/bỏ cue, hoặc để input lực thắng
  hẳn, mới khôi phục đầy đủ.
- **Ước lượng lực làm input phụ khôi phục hoàn toàn — chừng nào
  ước lượng còn sạch:** `g = f + eps` cho `beta = 0, delta = 1`,
  độ nhạy/phát hiện 1, báo động giả 0, và vẫn học mòn khớp
  (`c = 1/2` khi `w = 1/2`, nơi model gốc báo động giả 0,2500 còn
  fine-tune ngây thơ phát hiện 0). Census: độ nhạy = 1 ở 40/40 ô.
  Nhưng nhiễu ước lượng mở lại cửa cue: `Var(eta) = 1/8, 1/2, 2`
  cho độ nhạy `1/2, 1/5, 1/17` — cue quay lại hấp thụ phần lực mà
  ước lượng nhiễu không giải thích được. Và chính việc **đặt g = 0
  khi dùng** là thứ bảo vệ: để g sống khi triển khai thì độ nhạy
  phần dư đúng 0.
- **Ridge chỉ trên hệ số cue đánh đổi MSE lấy cảm lực, nhưng đắt:**
  `lambda = 1/4` cho độ nhạy 0,5000, MSE 0,1250 → 0,3750, phát hiện
  chỉ 0,2500; muốn độ nhạy 0,8000 cần `lambda = 1`, MSE 0,7650.
  Phạt đều mọi hệ số còn tệ hơn (kéo cả hệ số lệnh motor).
- **Lệnh motor cũng rò lực:** bộ điều khiển bù lực
  (`u = u0 - theta*f`) làm chính `u` tiết lộ `f`; model không cue
  với `theta = 1/4, 1/2, 1` có độ nhạy `16/17, 4/5, 1/2`. Bỏ cue
  không đủ nếu vòng điều khiển đã ghi lực vào lệnh.
- **Optimizer quyết định tốc độ mù:** ở `q = 1/50`, gradient descent
  thường hấp thụ beta theo độ cong `Var(s) = 49/2500` — sau 10 bước
  beta mới 0,3592 (độ nhạy 0,8204), 100 bước 1,7237. Cập nhật chuẩn
  hoá kiểu sign/Adam đi bước cố định bất kể độ hiếm: beta chạm 2
  sau 10 bước, độ nhạy 0. "2% walk cũng đủ hại" cần optimizer
  chuẩn hoá hoặc đủ epoch; early stopping bảo vệ được với GD thường
  nhưng không với Adam.
- **Momentum observer trả giá bằng lực kéo tối thiểu:** observer
  `f_hat` hệ số `kappa` trên phần dư model gốc, lực kéo 4 bước:
  `kappa = 1/4` đáp ứng 0,6836 nên cần lực ≥ 1,0971 mới qua ngưỡng
  0,7500 (phần dư tức thời cần đúng 0,7500), đổi lại phương sai
  nhiễu 0,0179 so 0,1250. Observer chậm thì êm nhưng người dẫn tay
  phải kéo mạnh hơn — đúng đánh đổi paper báo.
- **Phân bổ dữ liệu (curation):** 12 batch, ít nhất nửa phải là dữ
  liệu gần đây (mòn 1/2), batch sensor là walk được ghi lực để trừ
  khỏi log. Không sensor: độ nhạy tốt nhất 0,3750, phát hiện 0.
  Sensor tăng dần khôi phục đơn điệu; 9/12 batch sensor đạt phát
  hiện 1, báo động giả 0; 12/12 độ nhạy 0,8750 (chưa tới 1 vì cue
  và hằng số vẫn chia nhau độ mòn khi mọi batch đều `s = 1`).

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 23 test
python3 -m benchmarks.run                  # 10 bảng exact
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact rational (`Fraction`, stdlib-only) model of how fine-tuning a
world model on logs with unrecorded external forces destroys force
sensing, inspired by arXiv:2612.38820 (abstract only; the paper's
robot and numbers are not reproduced). One-step dynamics
`delta = u + f + w + eps` with a recorded state cue that may reveal
the hidden force `f`; policies are exact OLS/ridge regressions and
sensing is the deployment residual. Findings: training MSE improves
in 40/40 census cells while sensitivity collapses to 0 under a
perfect cue; contamination of 1/50 blinds as completely as 1/2
because a rare but perfectly revealing cue receives the full force
coefficient; dropping the cue keeps sensitivity but the intercept
absorbs the mean tug and breaks threshold detection; recording the
force is not enough while the cue remains (min-norm credit split
leaves sensitivity 4/5); the paper's force-estimate-as-input trick
restores sensitivity 1 and still learns wear, but estimate noise
reopens the cue (sensitivity 1/2, 1/5, 1/17); compensating
controllers leak force into the recorded command itself; normalised
optimizers blind in 10 steps where plain GD needs ~100; and sensor
batches in data curation recover sensitivity monotonically.
