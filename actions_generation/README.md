# actions_generation: sinh actions có cơ sở (bước 2e)

Thay việc viết tay `ACTIONS` trong `tdp/search.py` bằng một quy trình 5 tầng. Mỗi action mới trả lời được:
*nó thuộc ngôn ngữ nào*, *nó sinh ra từ chỗ mất leg nào*, *vì sao giữ lại*.

## Chạy

Mở `generate_actions.ipynb` trong VS Code, chọn kernel như các notebook khác, rồi **Run All**.
Notebook tự tìm thư mục gốc dự án nên chạy được từ thư mục này. Kết quả của lần chạy gần nhất đã được lưu sẵn trong notebook.

- Cần `results/02_search/rule.pkl` (luật hiện tại). `results/01_benchmark/eq.npz` là tùy chọn.
- Kích thước đầy đủ (100k tay mỗi pool, 200k ván holdout): khoảng 30–45 phút với 11 worker. Phần lớn thời gian là dựng biên Pareto.
- Chạy thử nhanh: đặt `TDP_SMOKE=1` và `TDP_RESULTS=<thư mục tạm>` trước khi mở notebook.
- Test: `python -m pytest actions_generation` (từ thư mục gốc, ~15 giây).

## Hai phiên bản

| Notebook | Xuất phát | Dùng để |
|---|---|---|
| `generate_actions.ipynb` | Luật của bước 2; tập action ban đầu = `ACTIONS` có sẵn | Tìm action **bổ sung** cho luật hiện tại |
| `generate_actions_from_greedy.ipynb` | Greedy, không ngoại lệ; tập ban đầu rỗng (`START_FROM = "greedy"`) | Kiểm tra "chính thức": action có sẵn có tự được tìm lại không (`existing_actions_rank.csv`). Bước ghép thử chèn ở mọi vị trí. Kết quả → `results/02e_actions_generation_greedy/` |

## Các tầng

| Tầng | Ý tưởng | File |
|---|---|---|
| 1. DSL | Action = ngưỡng loại tay theo leg (`L1>=pair`, `L1>=Q-high`, `L2>=two pair`, `L3 best type`...) + thứ tự ưu tiên leg (6 hoán vị). Độ phức tạp = số primitive. Có 740 action với độ phức tạp ≤ 3. | `dsl.py` |
| 2. Mục tiêu | `regret = V(BR với người chơi hiện tại) − V(luật hiện tại)`, gom theo chuyển dịch loại tay | `synth.regret_groups` |
| 3. Tổng hợp ngược | Mỗi nhóm regret lớn → action đơn giản nhất lấy lại ≥ 80%; `dsl_gap` đánh dấu nhóm DSL chưa diễn đạt được | `synth.synthesize` |
| 4. Chọn tập | Column generation: lợi ích biên − λ·độ phức tạp, bắt đầu từ `ACTIONS` hiện có | `synth.greedy_select` |
| 5. Kiểm định | Điều kiện gốc (vùng chứa 98% lợi ích) + cây độ sâu 2 fit trên pool sinh; đo trên pool kiểm định sau khi người chơi thích nghi lại (Bonferroni); ghép thành luật; chấm lại một lần trên holdout | notebook |

**Vì sao tính nhanh mà vẫn chính xác** (`engine.py`): mọi ngưỡng trong DSL là tập "đóng lên trên" (cách xếp nào mạnh hơn ở cả 3 leg vẫn thỏa), nên cách xếp action chọn luôn nằm trên biên Pareto (~110 điểm/tay thay vì ~22.700 cách xếp). Test so khớp với `tdp.arrange.choose` và `HouseWay.arrange`.
Ràng buộc kiểu "Leg 3 *không quá* X" không đóng lên trên nên cố ý để ngoài DSL.

## Kết quả → `results/02e_actions_generation/`

| File | Nội dung |
|---|---|
| `regret_groups.csv` | Regret theo chuyển dịch loại tay |
| `actions_all.csv` | Lợi ích oracle của mọi action trong DSL (action trùng kết quả được gộp, cột `same_as`) |
| `synthesis.csv` | Nhóm regret → action đơn giản nhất, `dsl_gap` |
| `selection_curve.csv` | Đường column generation |
| `validation.csv` | dV chống người chơi thích nghi lại: oracle và cây |
| `generated_actions.pkl` | Action đã qua kiểm định, **cùng định dạng** `tdp.search.ACTIONS` |
| `rule_candidate.pkl/.txt` | Luật ứng viên (không ghi đè luật của bước 2) |
| `summary.json`, `generate.log` | Tổng hợp, log có giờ |

Đưa action mới vào bước 2: trong `02_search.ipynb`, trước `search.search(...)`:
```python
import pickle
from tdp import search
search.ACTIONS += pickle.load(open("results/02e_actions_generation/generated_actions.pkl", "rb"))
```
File pickle chứa `GenConstraint` nên cần thư mục `actions_generation` nằm trong dự án khi load.
