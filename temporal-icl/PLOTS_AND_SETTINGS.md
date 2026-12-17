# Temporal-ICL: Code, Settings & Plot Guide

Tài liệu này tóm tắt **toàn bộ cấu hình thí nghiệm (synthetic AR(1) + real-world)**, **script tương ứng**, và **ý nghĩa của từng ảnh plot** trong thư mục `all_plots/` để dễ tái lập và phân tích.

---

## 1. Cấu trúc Code chính

| File | Chức năng |
| :--- | :--- |
| `protocol.py` | Sinh chuỗi AR(1) Gaussian ($\rho \in [0, 1)$), coupled query $x_q(a) = a x_m + \sqrt{1-a^2}\,z$, và Bayes/Ridge posterior mean (`full-context` & `last-point`). |
| `run.py` | Huấn luyện & đánh giá `GargModel` (GPT-2 SDPA) trên dữ liệu synthetic AR(1); hỗ trợ `--mix-independent`, `--resume`, `pilot`, `evaluate`, `summarize`, `plot`. |
| `real_data.py` | Tải & chia dữ liệu thật theo thời gian (`70% train / 15% val / 15% test`, chuẩn hóa chỉ bằng train): **ETTh1**, **Exchange Rate**, **Jena Weather** (hoặc `--csv` tùy chọn). |
| `run_real.py` | Huấn luyện & đánh giá `GargModel` trên dữ liệu thật với 2 chế độ `--task-mode real_features` và `real_target`, so sánh `mix = 0.0, 0.5, 1.0`, kèm `Full Ridge`, `Last-point`, và đối chứng anchor. |
| `plot_focus.py`, `plot_results.py`, `plot_heldout.py`, `plot_mix.py`, `plot_confirm_mix.py` | Các script vẽ biểu đồ cho từng giai đoạn `large200k`, `large400k`, `mix200k`, `confirm200k`. |
| `launch_*.sh` | Các script bash chạy thực tế trên GPU server. |

---

## 2. Setting chung

### A. Synthetic AR(1) (`run.py`)
- **Mô hình**: `GargModel` (`width=64`, `layers=3`, `heads=2`, GPT-2 SDPA, không dropout).
- **Dữ liệu**: $d=20$, độ dài context $m=40$, $w \sim \mathcal{N}(0, I_d/d)$ mới mỗi prompt, nhãn context $y_i = w^\top x_i + \epsilon_i$ ($\sigma=0.1$), batch `64`, AdamW `lr=3e-4`, FP32.
- **Cách đọc mọi biểu đồ**:
  - **Màu đường = Cách TRAIN** (query cuối lúc train là độc lập $a=0$, nối chuỗi $a=0.9$, hay trộn `mix`).
  - **Panel = Bài TEST** (tất cả mô hình đều được đóng băng và chấm trên **cùng một tập test cố định**).
- **Khái niệm chính**:
  - **Evaluation Coupling ($a$)**: độ liên kết giữa query test và điểm cuối context $x_m$: $x_q(a) = a x_m + \sqrt{1-a^2}\,z$. ($a=0$: độc lập; $a=0.9$: điểm kế tiếp chuỗi AR(1)).
  - **Bayes Excess**: $\text{MSE}_{\text{Transformer}} - \text{MSE}_{\text{Bayes}}$.
  - **Innovation**: phần thông tin mới $\sqrt{1-a^2}\,z$ độc lập với $x_m$, đo qua nửa hiệu $\frac{1}{2}(\hat{y}(q_+) - \hat{y}(q_-))$.
  - **Moving Anchor / Preserving Anchor**: dời cặp cuối $(x_m, y_m)$ lên vị trí sớm hơn vs. xáo các cặp trước nhưng giữ nguyên cặp cuối ở vị trí cuối.

### B. Real-World Datasets (`run_real.py`)
- **Dataset đã chạy xong**: **ETTh1** (điện lực theo giờ, `12.194` train / `2.613` test, 7 kênh, $\hat{\rho}_1 = 0.9371$).
- **Dataset đã cấu hình sẵn**: **Exchange Rate** (tài chính theo ngày, 8 kênh, $\hat{\rho}_1 = 0.9986$) và **Jena Weather** (khí tượng theo giờ, 14 kênh, $\hat{\rho}_1 = 0.9318$).
- **2 chế độ task**:
  - `real_features`: $x_t$ là 7 kênh thật ETTh1, $y_t = w^\top x_t + \epsilon_t$ ($w$ mới mỗi prompt).
  - `real_target`: $x_t$ là 6 kênh phụ tải thật, $y_t = s \cdot \text{OT}_t + b$ dùng trực tiếp kênh nhiệt độ dầu `OT` thật (thêm affine ngẫu nhiên mỗi prompt để buộc học in-context).
- **Query**: `h1, h2, h4, h8, h24, h72` là dự đoán cách điểm cuối context `1..72` giờ tới; `indep` là query cách điểm cuối ít nhất `168` giờ (1 tuần).
- **Cấu hình chạy**: `context=40`, `batch=64`, `width=64, layers=3, heads=2`, `100.000` bước × 3 seed (`0, 1, 2`), chấm trên `512` task của tập `test`.

---

## 3. Danh sách toàn bộ Plot trong `all_plots/` & Ý nghĩa

### Nhóm 1 · Synthetic AR(1): 0–200k bước (`launch_large200k.sh`, `plot_focus.py`, `plot_results.py`)
*Setting: 4 nhánh (A/B/C/D) × 3 seed (`0, 1, 2`), 200k bước, chấm trên 256 task. Xanh = train query độc lập; Đỏ = train query nối chuỗi ($a=0.9$).*

1. **`all_plots/large200k__focus-rho09.png`** — Đường học 0–200k trên test $\rho=0.9$ (2 panel: Independent $a=0$ vs Sequential $a=0.9$). Nhánh đỏ học sequential rất sớm nhưng lỗi independent tăng cao; nhánh xanh đứng yên tới ~30k–50k rồi giảm mạnh cả hai.
   ![large200k focus rho09](all_plots/large200k__focus-rho09.png)

2. **`all_plots/large200k__rho09.png`** — Bản mở rộng 6 chỉ số ở $\rho=0.9$ (Clean MSE, Bayes Excess, Innovation, Moving/Preserving Anchor).
3. **`all_plots/large200k__rho09-heatmap.png`** — Heatmap số bước $\times$ evaluation coupling $a \in [0, 0.9]$ ở $\rho=0.9$. Vùng lỗi thấp của nhánh đỏ chỉ bám ở $a$ lớn; nhánh xanh mở rộng xuống $a=0$.
4. **`all_plots/large200k__rho00.png`** — Bản 6 chỉ số khi test trên dữ liệu IID ($\rho=0$).
5. **`all_plots/large200k__rho00-heatmap.png`** — Heatmap tương ứng trên test IID ($\rho=0$).

---

### Nhóm 2 · Synthetic AR(1): Kéo dài lên 400k bước & Held-out (`launch_priority1_heldout.sh`, `launch_priority2_400k.sh`, `plot_heldout.py`)
*Setting: Nối tiếp 2 nhánh $\rho=0.9$ (`a=0` vs `a=0.9`, 3 seed) từ 200k lên 400k; đánh giá held-out trên 2 cohort mới × 1.024 task.*

6. **`all_plots/large400k__focus-rho09-400k.png`** — Đường học 0–400k: tăng gấp đôi số bước không xóa được khoảng cách (independent MSE: `0.549` vs `1.278`).
7. **`all_plots/large400k__rho09-400k.png`** — 6 chỉ số đầy đủ tới 400k.
8. **`all_plots/large400k__rho09-400k-heatmap.png`** — Heatmap 0–400k theo coupling $a$.
9. **`all_plots/large400k__heldout-rho09.png`** — Kiểm chứng held-out tại `50k, 100k, 150k, 200k`.
10. **`all_plots/large400k__heldout-rho09-400k.png`** — Kiểm chứng held-out mở rộng tới `400k`.

---

### Nhóm 3 · Synthetic AR(1): Trộn Query độc lập & Xác nhận độc lập (`launch_mix200k.sh`, `launch_confirm_mix200k.sh`, `plot_mix.py`, `plot_confirm_mix.py`)
*Setting: Giữ context AR(1) $\rho=0.9$, thay đổi tỷ lệ trộn query độc lập trong mỗi batch lúc train.*

11. **`all_plots/mix200k__mix-heldout.png`** — Thăm dò 4 mức trộn `0%, 10%, 50%, 100%` (3 seed `0–2`, 200k bước, held-out): chỉ `10%` đã giảm mạnh lỗi độc lập (`1.375 → 0.773`), mức `50%` đạt tốt nhất trên cả 2 phép đo (`0.525` độc lập, `0.160` nối chuỗi).
    ![mix200k heldout](all_plots/mix200k__mix-heldout.png)

12. **`all_plots/confirm200k__confirm-mix-heldout.png`** — **Lượt xác nhận độc lập** trên **6 seed train mới (`3–8`)** và 2 cohort held-out × 1.024 task (`0%` vs `50%`, 200k bước):
    - Independent MSE: `1.479 ± 0.029` (`mix=0.0`) $\to$ **`0.603 ± 0.074`** (`mix=0.5`), chênh lệch ghép cặp **`-0.876 ± 0.091`**.
    - Sequential MSE: `0.195 ± 0.002` (`mix=0.0`) $\to$ **`0.181 ± 0.022`** (`mix=0.5`), chênh lệch ghép cặp **`-0.014 ± 0.022`**.
    ![confirm200k heldout](all_plots/confirm200k__confirm-mix-heldout.png)

---

### Nhóm 4 · Real-World Dataset: ETTh1 (`run_real.py`)
*Setting: `ETTh1.csv`, 3 nhánh `mix = 0.0` (đỏ), `0.5` (xanh dương), `1.0` (xanh lá) × 3 seed (`0–2`), 100k bước, chấm trên 512 task tập `test`.*

13. **`all_plots/real_etth1_features__real-icl-summary.png`** — Chế độ **`real_features`** ($X$ thật 7 kênh, $y = w^\top x + \epsilon$):
    - Panel 2 (`h=1`): nhánh đỏ học rất nhanh trong `0–20k` bước đầu.
    - Panel 3 (Horizon): nhánh đỏ lộ rõ chu kỳ 24h (đỉnh lỗi ở `h8`, tụt ở `h24` giống `Last-point`), còn `mix=0.5` và `1.0` học gần sát `Full Ridge`.
    ![ETTh1 real_features](all_plots/real_etth1_features__real-icl-summary.png)

14. **`all_plots/real_etth1_target__real-icl-summary.png`** — Chế độ **`real_target`** ($X$ thật 6 kênh + mục tiêu thật `OT`):
    - **Đường đỏ (`seq only`) nằm hẳn dưới cùng ở cả 3 panel và mọi horizon (`h1 → h72 → indep`)**: `h1 ≈ 0.014` (thấp hơn `Full Ridge = 0.043`), `indep ≈ 0.24` (nhỉnh hơn `Full Ridge = 0.270`), trong khi `50%` và `100% indep` bị overfit mạnh do distribution shift theo mùa giữa tập Train và Test tương lai.
    ![ETTh1 real_target](all_plots/real_etth1_target__real-icl-summary.png)
