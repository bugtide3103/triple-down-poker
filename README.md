# Triple Down Poker — House Way solver

Code cho lời giải trong doc "Triple Down Poker — Lời giải House Way". Đối thủ dùng để chấm là **người chơi biết House Way và best-respond với nó** (trường hợp xấu nhất cho nhà cái, khớp với "skilled player" của đề).

## Lời giải hiện tại

House Way = luật tham lam + 5 ngoại lệ, xét theo thứ tự, ngoại lệ đầu tiên khớp thì dùng
(`results/02_search/rule.txt`):

```
Luật gốc (greedy): Leg 3 = tay 5 lá mạnh nhất từ 13 lá; Leg 2 = tay 5 lá mạnh nhất từ 8 lá còn lại;
                   Leg 1 = 3 lá cuối. Hòa thì giữ lá cao hơn cho leg sau.
Ngoại lệ 1. Straight+ in Leg 2, Leg 1 strong
   IF greedy Leg 2 ≤ thùng VÀ greedy Leg 1 là mậu thầu
   THEN Leg 2 ≥ sảnh; trong đó Leg 1 mạnh nhất, rồi Leg 3, rồi Leg 2.
Ngoại lệ 2. Leg 3 cheap, pair to Leg 1                                    (mới)
   IF greedy Leg 1 là mậu thầu VÀ số đôi ≤ 3 VÀ lá lẻ cao nhất ≤ K
   THEN Leg 3 giữ loại tay tốt nhất 13 lá làm được VÀ Leg 1 ≥ đôi; trong đó Leg 3 dùng lá thấp nhất
        vẫn giữ loại tay, Leg 2 mạnh nhất, rồi Leg 1.
Ngoại lệ 3. Two pair+ in Leg 2, flush+ in Leg 3, Leg 1 strong             (điều kiện mới)
   IF greedy Leg 1 là mậu thầu VÀ số đôi ≤ 4
   THEN Leg 2 ≥ thú VÀ Leg 3 ≥ thùng; trong đó Leg 1 mạnh nhất, rồi Leg 2.
Ngoại lệ 4. Leg 1 strong, then Leg 3
   IF greedy Leg 3 ≤ thùng VÀ greedy Leg 1 là mậu thầu
   THEN Leg 1 mạnh nhất, rồi Leg 3, rồi Leg 2.
Ngoại lệ 5. Leg 3 keeps its type, Leg 1 strong   (luôn áp dụng được: bắt mọi tay còn lại)
   THEN Leg 3 giữ loại tay tốt nhất 13 lá làm được; trong đó Leg 1 mạnh nhất, rồi Leg 2.
```

So với luật 4 ngoại lệ trước: thêm ngoại lệ 2, và ngoại lệ "Two pair+ … flush+" đổi điều kiện (trước là
"lá lẻ cao thứ hai ≥ 10 VÀ greedy Leg 2 ≤ sảnh"). Ba ngoại lệ còn lại giữ nguyên. Các action lấy từ `ACTIONS` trong
`tdp/search.py` (một phần do `archive/actions_generation` tìm ra); điều kiện do cây quyết định trong `search.ipynb` chọn.

### Kết quả (`search.ipynb`: 100k ván, CDF từ 100k tay, seed 0)

Mọi luật đều đấu với người chơi BR đã thích nghi lại với chính luật đó, trên **cùng** 100k ván:

| Nhà cái | E[W] (leg/ván) | 95% CI | Tỉ lệ thắng leg | P(W ≥ 2) |
|---|---|---|---|---|
| Greedy (không ngoại lệ) | 1.030 | 1.025–1.035 | 34.3% | 27.3% |
| Luật 4 ngoại lệ trước (bước 4 bên dưới) | 1.423 | 1.418–1.429 | 47.4% | – |
| **House Way hiện tại (5 ngoại lệ)** | **1.431** | **1.426–1.436** | **47.7%** | **47.2%** |

- **So với luật 4 ngoại lệ: +0.008 leg/ván.** Hai thay đổi đều qua kiểm định cặp (t = 6.4 và 4.7, ngưỡng Bonferroni ≈ 3).
- **Số leg thắng** P(W = 0/1/2/3): 13.7% / 39.1% / 37.6% / 9.6%.
- **Regret** so với cách xếp tốt nhất chống chính người chơi BR này: 0.083 leg/ván.
- Tham khảo: lần chấm trước của luật 4 ngoại lệ (`score.ipynb`, 500k ván, CDF 1M tay, seed 7) là 1.421; optimal dealer
  1.505; giá trị trò chơi 1.509–1.513.
- **Chưa chấm lại bằng `score.ipynb`.** Số trên đo trên cùng các ván mà tìm kiếm dùng để chọn luật nên hơi lạc quan;
  cần chạy `score.ipynb` (seed mới) cho cả hai luật để có số nộp.

**Đọc 47% thế nào:** đây là tỉ lệ thắng **từng leg** chống người chơi giỏi nhất có thể (biết luật và khai thác nó).
Ngay cả nhà cái tối ưu, không bị giới hạn bởi luật đơn giản, cũng chỉ đạt ~50%: trò chơi gần như cân bằng, dù nhà cái
thắng khi hòa. Vì vậy trần thực tế là ~50%, không phải 100%. Chống người chơi bình thường (không khai thác luật), con số
sẽ cao hơn.

### Quá trình tìm (`results/02_search/regret_curve.csv`)

| Bước | Thay đổi | E[W] | dV | t |
|---|---|---|---|---|
| 0 | greedy | 1.030 | | |
| 1 | thêm "Leg 3 keeps its type, Leg 1 strong" | 1.256 | +0.226 | 100.9 |
| 2 | thêm "Straight+ in Leg 2, Leg 1 strong" ở vị trí 1 | 1.376 | +0.120 | 76.9 |
| 3 | thêm "Leg 1 strong, then Leg 3" ở vị trí 2 | 1.405 | +0.029 | 21.5 |
| 4 | thêm "Two pair+ in Leg 2, flush+ in Leg 3, Leg 1 strong" ở vị trí 2 (= luật 4 ngoại lệ cũ) | 1.423 | +0.019 | 14.2 |
| 5 | thêm "Leg 3 cheap, pair to Leg 1" ở vị trí 2 | 1.428 | +0.005 | 6.4 |
| 6 | chọn lại điều kiện của "Two pair+ in Leg 2, flush+ in Leg 3, Leg 1 strong" | 1.431 | +0.003 | 4.7 |

Mỗi vòng, ứng viên gồm: **thêm** một action ở mọi vị trí, **chọn lại điều kiện** (refit) hoặc **bỏ** một ngoại lệ,
và **đổi** (swap) một ngoại lệ lấy action khác ở bất kỳ vị trí nào, để khi đã đủ `MAX_EXCEPTIONS` vẫn có thể thay ngoại lệ
yếu bằng ngoại lệ tốt hơn. Điều kiện của mỗi ngoại lệ do cây quyết định nông (`MAX_DEPTH = 2`, `MIN_LEAF = 300`) chọn.
Ứng viên chỉ được giữ nếu thắng kiểm định cặp chống người chơi BR đã thích nghi lại với luật mới.
Với `MAX_EXCEPTIONS = 5`, tìm kiếm dừng vì không còn ứng viên nào có lợi (kể cả swap), không phải vì chạm giới hạn.
Phần regret còn lại rải rác (nhóm lớn nhất chỉ 0.004 leg/ván, `results/02_search/regret_groups.csv`) và cần action
mới mà 10 action hiện có không tạo ra được.

## Chạy trên VS Code

1. Cài extension **Python** và **Jupyter** cho VS Code.
2. Mở thư mục này, tạo môi trường và cài thư viện:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   python -m pytest tests          # ~2 phút
   ```
3. Mở notebook, chọn kernel `.venv`, rồi bấm **Run All**: `search.ipynb` trước, rồi `score.ipynb`.
   Các notebook trong `archive/` không bắt buộc.

| Notebook | Nội dung | Kết quả lưu vào |
|---|---|---|
| `search.ipynb` | Luật tham lam + tối đa `MAX_EXCEPTIONS = 5` ngoại lệ. Mỗi vòng thử thêm ngoại lệ ở mọi vị trí, chọn lại điều kiện, bỏ, hoặc đổi (`SWAP`) ngoại lệ cũ; mọi ứng viên được kiểm định chống người chơi BR đã thích nghi lại. Có checkpoint. | `results/02_search/` (`rule.pkl`, `rule.txt` là luật nộp) |
| `score.ipynb` | Kết quả nộp: E[W], tỉ lệ thắng từng leg, P(thắng 0/1/2/3 leg), tỉ lệ tay dùng từng ngoại lệ, regret so với optimal. | `results/04_score/` |
| `archive/01_benchmark.ipynb` | Fictitious play trên pool tay cố định → người chơi equilibrium (đối thủ phụ) và rule "optimal" (trần để đo regret). Không bắt buộc; thiếu nó thì `search.ipynb` chạy không có benchmark. | `results/01_benchmark/` |
| `archive/02c_check_exception.ipynb` | Kiểm tra cơ chế: ngoại lệ hiện tại có làm hại nhóm tay nào không. | `results/02c_exception_check/` |
| `archive/03_br_checks.ipynb` | BR mô phỏng sát BR thật đến đâu: nhiễu CDF theo `n_cdf`, và lợi thế của người chơi biết việc rút bài khỏi shoe. | `results/03_br_checks/` |
| `archive/actions_generation/generate_actions.ipynb` | Bước 2e: sinh action có cơ sở (DSL ngưỡng leg + thứ tự ưu tiên, tổng hợp ngược từ regret, chọn tập, kiểm định). Action tìm được được thêm vào `ACTIONS` để `search.ipynb` dùng. Bản `_from_greedy` chạy lại từ greedy, không dựa vào action có sẵn. Xem `archive/actions_generation/README.md`. | `results/02e_actions_generation*/` |

Mỗi notebook có một ô tham số ở đầu (`N_GAMES`, `N_CDF`, `N_DISC`, `WORKERS`, ...; mặc định 100k ván/tay). Mọi bước đều ghi log có giờ (`*.log`) cạnh kết quả.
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
| `archive/actions_generation/` | DSL action, engine tính action trên biên Pareto, tổng hợp và chọn action |
| `tdp/rules.py`, `tdp/search.py`, `tdp/discover.py` | Luật tham lam + ngoại lệ `IF điều kiện THEN ràng buộc leg`, tìm kiếm từng bước có kiểm định (thêm / refit / bỏ / swap), nhóm regret |
| `tdp/checks.py` | Đo nhiễu CDF và hiệu ứng rút bài |
| `tdp/evaluate.py` | Thống kê và lần chấm điểm cuối |
| `tdp/store.py`, `tdp/parallel.py` | Đường dẫn kết quả, log; chạy song song |

Thêm ngoại lệ mới: chạy `archive/actions_generation/generate_actions.ipynb` rồi thêm action tìm được vào `ACTIONS` trong
`tdp/search.py` và chạy lại `search.ipynb`. Các notebook chẩn đoán cũ (`02b_diagnose`, `02d_action_ceiling`) nằm trong `archive/`. Feature mới cho điều kiện: thêm vào cuối `FEATURES`
trong `tdp/rules.py` để các luật đã lưu vẫn chạy.

## Giả định

- Người chơi biết House Way và cũng phải xếp L1 ≤ L2 ≤ L3 (cần xác nhận với ban tổ chức).
- Leg 1 (3 lá) không tính sảnh và thùng. Thứ tự hạng: mậu thầu < đôi < thú < sám < sảnh < thùng < cù lũ < tứ quý < thùng phá sảnh < five of a kind < royal flush.
- `FLUSH_CARD_BY_CARD = True` trong `tdp/strength.py`: thùng so từng lá (K-K-Q-J-10 = [K,K,Q,J,10]); đôi/thú/cù lũ so theo nhóm.
- A-2-3-4-5 là sảnh 5 (sảnh nhỏ nhất); J-Q-K-A-2 không phải sảnh.
- Leg 3 lá so với leg 5 lá bằng cùng thang điểm, đệm 0 (sám 7 ở L1 < 7-7-7-A-K ở L2).
