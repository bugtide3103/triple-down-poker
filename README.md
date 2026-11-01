# Triple Down Poker — House Way solver

Code cho lời giải trong doc "Triple Down Poker — Lời giải House Way". Đối thủ dùng để chấm là **người chơi biết House Way và best-respond với nó** (trường hợp xấu nhất cho nhà cái, khớp với "skilled player" của đề).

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
| `tdp/rules.py`, `tdp/search.py`, `tdp/discover.py` | Luật tham lam + ngoại lệ `IF điều kiện THEN ràng buộc leg`, tìm kiếm từng bước có kiểm định |
| `tdp/checks.py` | Đo nhiễu CDF và hiệu ứng rút bài |
| `tdp/evaluate.py` | Thống kê và lần chấm điểm cuối |
| `tdp/store.py`, `tdp/parallel.py` | Đường dẫn kết quả, log; chạy song song |

Thêm ngoại lệ mới: thêm hành động vào `ACTIONS` trong `tdp/search.py` (gợi ý từ `regret_groups.csv` của bước 2,
`02b_diagnose`, `02c_check_exception` và `02d_action_ceiling`). Feature mới cho điều kiện: thêm vào cuối `FEATURES`
trong `tdp/rules.py` để các luật đã lưu vẫn chạy.

## Giả định

- Người chơi biết House Way và cũng phải xếp L1 ≤ L2 ≤ L3 (cần xác nhận với ban tổ chức).
- Leg 1 (3 lá) không tính sảnh và thùng. Thứ tự hạng: mậu thầu < đôi < thú < sám < sảnh < thùng < cù lũ < tứ quý < thùng phá sảnh < five of a kind < royal flush.
- `FLUSH_CARD_BY_CARD = True` trong `tdp/strength.py`: thùng so từng lá (K-K-Q-J-10 = [K,K,Q,J,10]); đôi/thú/cù lũ so theo nhóm.
- A-2-3-4-5 là sảnh 5 (sảnh nhỏ nhất); J-Q-K-A-2 không phải sảnh.
- Leg 3 lá so với leg 5 lá bằng cùng thang điểm, đệm 0 (sám 7 ở L1 < 7-7-7-A-K ở L2).
