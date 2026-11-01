# Triple Down Poker — House Way solver

Code cho lời giải trong doc "Triple Down Poker — Lời giải House Way". Đối thủ dùng để chấm là **người chơi biết House Way và best-respond với nó** (trường hợp xấu nhất cho nhà cái, khớp với "skilled player" của đề).

## Lời giải hiện tại

House Way = luật tham lam + 4 ngoại lệ, xét theo thứ tự, ngoại lệ đầu tiên khớp thì dùng
(`results/02_search/rule.txt`):

```
Luật gốc (greedy): Leg 3 = tay 5 lá mạnh nhất từ 13 lá; Leg 2 = tay 5 lá mạnh nhất từ 8 lá còn lại;
                   Leg 1 = 3 lá cuối. Hòa thì giữ lá cao hơn cho leg sau.
Ngoại lệ 1. Straight+ in Leg 2, Leg 1 strong
   IF greedy Leg 2 ≤ thùng VÀ greedy Leg 1 là mậu thầu
   THEN Leg 2 ≥ sảnh; trong đó Leg 1 mạnh nhất, rồi Leg 3, rồi Leg 2.
Ngoại lệ 2. Two pair+ in Leg 2, flush+ in Leg 3, Leg 1 strong
   IF lá lẻ cao thứ hai ≥ 10 VÀ greedy Leg 2 ≤ sảnh
   THEN Leg 2 ≥ thú VÀ Leg 3 ≥ thùng; trong đó Leg 1 mạnh nhất, rồi Leg 2.
Ngoại lệ 3. Leg 1 strong, then Leg 3
   IF greedy Leg 3 ≤ thùng VÀ greedy Leg 1 là mậu thầu
   THEN Leg 1 mạnh nhất, rồi Leg 3, rồi Leg 2.
Ngoại lệ 4. Leg 3 keeps its type, Leg 1 strong   (luôn áp dụng được: bắt mọi tay còn lại)
   THEN Leg 3 giữ loại tay tốt nhất 13 lá làm được; trong đó Leg 1 mạnh nhất, rồi Leg 2.
```

Cả 4 action do `actions_generation` tìm ra. Điều kiện và vị trí do `02_search` chọn.

### Kết quả (`04_score`: 500k ván, CDF từ 1M tay, seed 7)

| Nhà cái | Đối thủ | E[W] (leg/ván) | Tỉ lệ thắng leg |
|---|---|---|---|
| Greedy (không ngoại lệ) | BR với greedy | 1.023 | 34.1% |
| **House Way hiện tại** | **BR với House Way** | **1.421** (CI 1.418–1.423) | **47.4%** |
| House Way hiện tại | Người chơi equilibrium | 1.426 | 47.5% |
| Optimal dealer (xếp tùy ý, BR với người chơi equilibrium) | BR với chính nó | 1.505 | 50.2% |
| Giá trị trò chơi (bước 1, fictitious play) | – | 1.509–1.513 | ≈ 50.3% |

- **Regret** so với optimal: 0.084 leg/ván (CI 0.083–0.086). Luật 4 dòng lấy lại **83%** khoảng cách greedy → optimal.
- **Từng leg** (nhà cái thắng): Leg 1 42.6%, Leg 2 50.8%, Leg 3 48.7%.
- **Số leg thắng** P(W = 0/1/2/3): 13.8% / 39.7% / 37.1% / 9.4%.
- **Tỉ lệ thắng theo ván** (thắng ≥ 2/3 leg, 500k ván): nhà cái **46.5%**, người chơi 53.5%.
  Chống người chơi equilibrium: 46.8%. Optimal dealer: 50.2%.
- **Tỉ lệ tay dùng**: ngoại lệ 1 30.9%, 2 20.6%, 3 19.5%, 4 29.0%; luật gốc 0% (ngoại lệ 4 bắt hết phần còn lại,
  nhưng nó vẫn dùng greedy làm điểm tham chiếu cho các điều kiện).

**Đọc 47% thế nào:** đây là tỉ lệ thắng **từng leg** chống người chơi giỏi nhất có thể (biết luật và khai thác nó).
Ngay cả nhà cái tối ưu, không bị giới hạn bởi luật đơn giản, cũng chỉ đạt ~50%: trò chơi gần như cân bằng, dù nhà cái
thắng khi hòa. Vì vậy trần thực tế là ~50%, không phải 100%. Chống người chơi bình thường (không khai thác luật), con số
sẽ cao hơn.

### Quá trình tìm (`results/02_search/regret_curve.csv`)

| Bước | Thay đổi | E[W] | Regret |
|---|---|---|---|
| 0 | greedy | 1.023 | 0.480 |
| 1 | thêm "Leg 3 keeps its type, Leg 1 strong" | 1.255 | 0.249 |
| 2 | thêm "Straight+ in Leg 2, Leg 1 strong" ở vị trí 1 | 1.371 | 0.133 |
| 3 | thêm "Leg 1 strong, then Leg 3" ở vị trí 2 | 1.399 | 0.105 |
| 4 | thêm "Two pair+ in Leg 2, flush+ in Leg 3, Leg 1 strong" ở vị trí 2 | 1.420 | 0.084 |

Mỗi bước được kiểm định chống người chơi BR đã thích nghi lại với luật mới (t ≥ 35). Tìm kiếm dừng vì chạm
`MAX_EXCEPTIONS = 4`, khi bước cuối vẫn còn lãi +0.021. Tăng giới hạn này có thể giảm regret thêm, đổi lại luật dài hơn.

## Chạy trên VS Code

1. Cài extension **Python** và **Jupyter** cho VS Code.
2. Mở thư mục này, tạo môi trường và cài thư viện:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   python -m pytest tests          # ~30 giây
   ```
3. Mở từng notebook theo thứ tự, chọn kernel `.venv`, rồi bấm **Run All**:

| Notebook | Nội dung | Kết quả lưu vào |
|---|---|---|
| `01_benchmark.ipynb` | Fictitious play trên pool tay cố định → người chơi equilibrium (đối thủ phụ) và rule "optimal" (trần để đo regret). Không bắt buộc. | `results/01_benchmark/` |
| `02_search.ipynb` | Luật tham lam + ngoại lệ. Mỗi vòng thử thêm ngoại lệ ở mọi vị trí, chọn lại điều kiện hoặc bỏ ngoại lệ cũ; mọi ứng viên được kiểm định chống người chơi BR đã thích nghi lại. Có checkpoint. | `results/02_search/` (`rule.pkl`, `rule.txt` là luật nộp) |
| `02c_check_exception.ipynb` | Kiểm tra cơ chế: ngoại lệ hiện tại có làm hại nhóm tay nào không. | `results/02c_exception_check/` |
| `actions_generation/generate_actions.ipynb` | Bước 2e: sinh action có cơ sở (DSL ngưỡng leg + thứ tự ưu tiên, tổng hợp ngược từ regret, chọn tập, kiểm định). Action tìm được được thêm vào `ACTIONS` để `02_search` dùng. Bản `_from_greedy` chạy lại từ greedy, không dựa vào action có sẵn. Xem `actions_generation/README.md`. | `results/02e_actions_generation*/` |
| `03_br_checks.ipynb` | BR mô phỏng sát BR thật đến đâu: nhiễu CDF theo `n_cdf`, và lợi thế của người chơi biết việc rút bài khỏi shoe. | `results/03_br_checks/` |
| `04_score.ipynb` | Kết quả nộp: E[W], tỉ lệ thắng từng leg, P(thắng 0/1/2/3 leg), tỉ lệ tay dùng từng ngoại lệ, regret so với optimal. | `results/04_score/` |

Mỗi notebook có một ô tham số ở đầu (`N_GAMES`, `N_CDF`, `WORKERS`, ...). Mọi bước đều ghi log có giờ (`*.log`) cạnh kết quả.
Nếu thiếu RAM, giảm `WORKERS` hoặc `N_GAMES`. Kiểm tra nhanh toàn bộ pipeline với kích thước tí hon:
`TDP_SMOKE=1 TDP_RESULTS=<thư mục tạm>` (biến môi trường) trước khi chạy notebook.

Nếu chưa chạy bước 1 hay 2, các bước sau dùng `results/eq.npz` / `results/rule.pkl` cũ (nếu có).

Xem một tay được xếp thế nào: `python main.py "Ks Kd Kc 9h 9s 8s 8d 8c 4h 4d 7c 5h 2s"`.
Lá bài: `As Kd Tc 2h` (T = 10, chất `s h d c`); lá lặp lại trong chuỗi là bản thứ hai của bộ 104 lá.

## Người chơi best response

- Các leg được tính riêng và người chơi không thấy bài nhà cái, nên BR chỉ cần CDF từng leg của House Way:
  tối đa Σᵢ P(leg i của nhà cái < xᵢ) trên mọi cách xếp hợp lệ (dùng `<` vì hòa thì nhà cái thắng).
- **Cache biên Pareto** (`tdp/fronts.py`): mỗi tay có ~22.700 cách xếp hợp lệ nhưng chỉ ~120 bộ (L1, L2, L3) không bị
  cách khác vượt ở cả ba leg. BR với mọi CDF luôn nằm trên biên này, nên biên được xây một lần (~6 ms/tay)
  và mỗi BR sau đó chỉ mất vài giây cho cả trăm nghìn tay (trước đây ~1,5 ms/tay cho mỗi lần BR).
  Test `tests/test_fronts.py` kiểm tra kết quả trùng khớp với vét cạn.
- Hai sai số còn lại (đo ở bước 3), cả hai làm E[W] của nhà cái hơi lạc quan: nhiễu khi ước lượng CDF và
  việc bỏ qua rút bài khỏi shoe.

## Cấu trúc code

| File | Nội dung |
|---|---|
| `tdp/strength.py`, `tdp/arrange.py` | Hàm độ mạnh `s(·)` (11 hạng), bảng tra 11.648 mức, vét cạn mọi cách xếp |
| `tdp/fronts.py` | Biên Pareto và best response nhanh |
| `tdp/sim.py` | CDF từng leg, `BestResponse`, fictitious play |
| `tdp/oracle.py` | Double oracle (LP) cho benchmark, hội tụ nhanh hơn fictitious play |
| `actions_generation/` | DSL action, engine tính action trên biên Pareto, tổng hợp và chọn action |
| `tdp/rules.py`, `tdp/search.py`, `tdp/discover.py` | Luật tham lam + ngoại lệ `IF điều kiện THEN ràng buộc leg`, tìm kiếm từng bước có kiểm định |
| `tdp/checks.py` | Đo nhiễu CDF và hiệu ứng rút bài |
| `tdp/evaluate.py` | Thống kê và lần chấm điểm cuối |
| `tdp/store.py`, `tdp/parallel.py` | Đường dẫn kết quả, log; chạy song song |

Thêm ngoại lệ mới: chạy `actions_generation/generate_actions.ipynb` rồi thêm action tìm được vào `ACTIONS` trong
`tdp/search.py` và chạy lại `02_search`. Các notebook chẩn đoán cũ (`02b_diagnose`, `02d_action_ceiling`) nằm trong `archive/`. Feature mới cho điều kiện: thêm vào cuối `FEATURES`
trong `tdp/rules.py` để các luật đã lưu vẫn chạy.

## Giả định

- Người chơi biết House Way và cũng phải xếp L1 ≤ L2 ≤ L3 (cần xác nhận với ban tổ chức).
- Leg 1 (3 lá) không tính sảnh và thùng. Thứ tự hạng: mậu thầu < đôi < thú < sám < sảnh < thùng < cù lũ < tứ quý < thùng phá sảnh < five of a kind < royal flush.
- `FLUSH_CARD_BY_CARD = True` trong `tdp/strength.py`: thùng so từng lá (K-K-Q-J-10 = [K,K,Q,J,10]); đôi/thú/cù lũ so theo nhóm.
- A-2-3-4-5 là sảnh 5 (sảnh nhỏ nhất); J-Q-K-A-2 không phải sảnh.
- Leg 3 lá so với leg 5 lá bằng cùng thang điểm, đệm 0 (sám 7 ở L1 < 7-7-7-A-K ở L2).
