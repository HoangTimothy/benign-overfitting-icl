# Transformer học gì từ chuỗi AR(1)?

Thí nghiệm này mở rộng bài toán hồi quy tuyến tính của Garg. Mục tiêu là đo khi nào Transformer khai thác phần thông tin từ điểm cuối context và khi nào nó học được quy tắc của task để dự đoán một query độc lập. Đơn vị chính là **bước cập nhật trọng số của model**, còn từng context và query được xử lý bằng forward pass.

## Thiết kế 2 × 2

Mỗi prompt lấy task mới \(w\sim\mathcal{N}(0,I_d/d)\). Context có nhãn \(y_i=x_i^\top w+\epsilon_i\), với nhiễu Gaussian độc lập có độ lệch chuẩn \(\sigma\). Sinh context từ \(x_1\sim\mathcal N(0,I_d)\) và \(x_i=\rho x_{i-1}+\sqrt{1-\rho^2}\,\xi_i\), trong đó \(\xi_i\sim\mathcal N(0,I_d)\) độc lập. `--rho` là tương quan giữa các điểm context liên tiếp. `--coupling` là tương quan giữa query và điểm context cuối. Trong bảng, \(x_m\) là điểm cuối và \(z\sim\mathcal N(0,I_d)\) độc lập.

| Nhánh | `--rho` | `--coupling` | Điều kiện train |
|---|---:|---:|---|
| A | 0 | 0 | Context IID, query độc lập |
| B | 0 | 0.9 | Context IID, query liên kết với điểm cuối |
| C | 0.9 | 0 | Context AR(1), query độc lập |
| D | 0.9 | 0.9 | Context AR(1), query nối tiếp |

Query có dạng \(q(a)=a x_m+\sqrt{1-a^2}z\). Các mức \(a\) giữ cùng phân phối biên của query. B so với A đo tác động của liên kết query trong context IID. D so với C đo tác động tương tự trong context AR(1). C so với A đo tác động của tương quan trong context khi train trên query độc lập. Giữ nguyên số bước, kiến trúc, batch, optimizer và loss mask giữa bốn nhánh. Mục tiêu so sánh chính dùng loss tại query cuối. Đây là lựa chọn thực nghiệm riêng, còn mục tiêu all-prefix của Garg là một phép đối chiếu khác.

## Cài đặt và chạy thử

Từ thư mục này, tạo môi trường Python 3.12. Trên server GPU, kiểm tra `nvidia-smi` và lấy lệnh cài PyTorch hỗ trợ CUDA phù hợp driver từ trang cài đặt chính thức. `torch.cuda.is_available()` phải trả `True` trước khi chạy `--device cuda`. [Hướng dẫn cài PyTorch](https://pytorch.org/get-started/locally/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Cài PyTorch bằng lệnh lấy từ trang PyTorch cho phần cứng của bạn.
python -m pip install -e '.[dev]'
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest -q
python run.py train --output runs/smoke --rho 0.9 --coupling 0.9 --seed 0 --steps 2 --eval-tasks 8 --device cpu
```

Ví dụ pilot một nhánh và pilot 12 run. Dùng đường dẫn đầu ra riêng cho mỗi lệnh điều phối. `10000` là mốc thử ban đầu. Chốt ngân sách chung sau khi đo tốc độ trên chính GPU sẽ dùng.

```bash
python run.py train --output runs/single/D-seed0 --rho 0.9 --coupling 0.9 --seed 0 --steps 10000 --device cuda
python run.py pilot --root runs/pilot --steps 10000 --device cuda --deadline-seconds 43200
python run.py plot --root runs/pilot --output pilot.png --eval-rho 0.9 --linked 0.9
```

Dùng thư mục đầu ra riêng cho từng nhánh và seed. Khi cần tiếp tục một run gián đoạn, dùng lại đúng cấu hình và thư mục đầu ra, thêm `--resume`. Resume kiểm tra hash nguồn và cấu hình. Lệnh `pilot` chạy seed train 0, 1 và 2 cho từng nhánh, bỏ qua run đã hoàn tất và tiếp tục run gián đoạn. `--deadline-seconds` yêu cầu dừng an toàn và ghi checkpoint khi tới giới hạn. Khi khởi động lại, cấp ngân sách mới cho lệnh và chừa thời gian để job ghi trạng thái cuối.

| Cờ train | Dùng để |
|---|---|
| `--dim`, `--context`, `--batch`, `--noise` | Chọn kích thước task, context, batch và độ nhiễu nhãn. |
| `--width`, `--layers`, `--heads` | Chọn kích thước Transformer. |
| `--eval-tasks`, `--eval-rhos`, `--eval-couplings` | Chọn kích thước cohort và các điều kiện đánh giá trên mỗi checkpoint. Mặc định 256 task, \(\rho_\text{eval}\in\{0,0.9\}\), \(a\in\{0,0.25,0.5,0.729,0.81,0.9\}\). Truyền danh sách cách nhau bằng khoảng trắng. |
| `--eval-seed` | Dùng chung giữa các nhánh để so sánh ghép cặp. Chốt protocol và chỉ số chính, sau đó chọn seed eval mới cho xác nhận và lưu ở thư mục riêng. |
| `--checkpoint-every` | Đặt khoảng cách checkpoint định kỳ. |
| `--objective final` / `--objective prefix` | Dùng `final` trong factorial. `prefix` là đối chứng theo kiểu Garg trên thiết lập IID, với các lựa chọn dữ liệu và cấu hình của repo này. |
| `--precision fp32` / `--precision bf16` | Dùng FP32 để kiểm tra ban đầu. Chỉ dùng BF16 khi GPU hỗ trợ, sau đó giữ precision giống nhau giữa các nhánh được so sánh. |
| `--mix-independent` | Xác suất thay query liên kết bằng query độc lập lúc train. Dùng ở nhánh train liên kết nếu pilot gợi ý cần kiểm tra can thiệp này. |

Mỗi run giữ `config.json`, `latest.pt`, các snapshot `model-########.pt` và dữ liệu theo từng task `metrics-########.npz`. `plot` ghi hình đường cong 6 panel tại đường dẫn yêu cầu và heatmap `*-heatmap.png` cạnh đó. Các đường mảnh là từng seed. Đường đậm lấy trung bình ở các checkpoint có chung giữa seed trong nhánh. Hình mặc định dùng context eval \(\rho=0.9\) và linked coupling 0.9. Dùng `--eval-rho` và `--linked` để chọn phép so khác nếu run đã lưu các mức tương ứng. Chỉ số xáo context được ghi tại \(a=0\) và giá trị \(a\) lớn nhất trong lưới eval.

Đánh giá lại các checkpoint đã lưu bằng cùng một seed xác nhận mới cho mọi nhánh. Lệnh sau chỉ chạy forward đánh giá. Thư mục `--output` phải chưa tồn tại.

```bash
python run.py evaluate --run runs/pilot/rho-0.9_a-0.9_seed-0 --output runs/heldout/D-seed0 --eval-seed 2000003 --device cuda
```

## Đọc chỉ số

| Chỉ số | Cách đọc |
|---|---|
| **Clean query MSE** | Sai số so với \(w^\top q\), đọc riêng cho query độc lập và query nối tiếp trên cùng model. |
| **Full-context Bayes MSE** | Mốc độ khó của dữ liệu. Posterior mean là ridge với hệ số \(d\sigma^2\) trong bài toán đã nêu. |
| **Excess MSE** | Bình phương khoảng cách giữa dự đoán của model và posterior mean Bayes. Kỳ vọng của đại lượng này bằng phần MSE vượt Bayes. Cách đo trực tiếp giảm nhiễu do lấy hiệu hai lỗi trên cùng target. |
| **Last-point Bayes MSE** | Mốc dự đoán tối ưu của một predictor chỉ có cặp \((x_m,y_m)\) và query. Model tiến gần mốc này sớm là dấu hiệu đáng kiểm tra thêm. |
| **Innovation MSE** | Giữ context cố định, dự đoán tại \(q_\pm=a x_m\pm\sqrt{1-a^2}z\). So nửa hiệu hai dự đoán với \(\sqrt{1-a^2}\,w^\top z\). `innovation_excess` lấy bình phương sai lệch với contrast Bayes rồi chia cho \(1-a^2\) để chuẩn hóa theo biên độ innovation. |
| **Shuffle delta / Anchor delta** | Độ đổi clean MSE trên đúng query khi xáo demonstrations với điểm cuối được giữ, hoặc dời điểm cuối. Delta dương nghĩa là phép xáo làm model dự đoán kém hơn. |

Nếu D giảm raw MSE nhanh hơn C trên query nối tiếp, xem tiếp excess MSE trên cùng cohort và lỗi innovation. Lợi thế trùng với mức chênh Bayes phù hợp với việc query nối tiếp dễ hơn. Nếu D tiến gần mốc last-point sớm nhưng independent excess MSE giảm chậm hơn C, có tín hiệu rằng tín hiệu thời gian thay đổi quỹ đạo học. Kiểm tra tín hiệu qua nhiều seed. Các phép đo đầu ra cũng có thể dẫn đến giả thuyết về vị trí, khi đó đối chứng tiếp theo là dời điểm neo nhưng giữ query và toàn bộ cặp \((x,y)\), cùng một phép xáo giữ nguyên điểm cuối.

Chốt trước cửa sổ update và một chỉ số chính cho xác nhận, chẳng hạn diện tích dưới đường independent excess MSE theo log-update từ bước 100 đến 10.000. Với chỉ số này, AUC(D) − AUC(C) dương nghĩa là D có lỗi độc lập tích lũy lớn hơn trong cửa sổ đã chốt. Giữ cả đường từng seed, dùng cùng thang giữa các nhánh và so sánh trên cùng task đánh giá. Đọc song song query nối tiếp, query độc lập và innovation qua checkpoint để xác định thời điểm các tín hiệu xuất hiện. Kiểm định độ lặp ở cấp seed train, dùng task ghép cặp để giảm nhiễu khi so chế độ query.

```bash
python run.py summarize --root runs/pilot --start 100 --end 10000 --eval-rho 0.9
```

Lệnh dùng các checkpoint chung trong cửa sổ đã chốt, trả AUC từng seed và hiệu D−C cho các seed có đủ hai nhánh. Hai đầu cửa sổ phải có dữ liệu ở mọi run. Seed train, development và held-out thuộc các luồng RNG riêng. Giữ cùng seed đánh giá và cùng thiết bị giữa các nhánh để giữ cohort ghép cặp. Khi tiến trình bị kill cứng, kiểm tra chắc chắn job đã dừng rồi mới bỏ thư mục rỗng `train.lock` và tiếp tục bằng `--resume`.

## Dùng 8 ngày GPU

1. **Smoke và đo tài nguyên.** Chạy ngắn trước. Ghi updates/s sau warmup, GPU memory, thời gian đánh giá, kích thước checkpoint và khả năng resume.
2. **Pilot 12 run.** Bốn nhánh với ba seed, đánh giá nhiều loại query trên cùng checkpoint. Ước lượng GPU-giờ từ tổng `updates / updates_per_second + eval_seconds + checkpoint_seconds` chia cho 3.600. Dùng một job mỗi GPU làm mốc ban đầu.
3. **Xác nhận.** Ưu tiên so C với D trên seed train và seed eval mới. Nếu pilot có tín hiệu lặp, mở từng biến như độ dài context, độ nhiễu hoặc \(\rho\) trung gian. Giữ phần ngân sách dự phòng cho các run bị gián đoạn và phép xác nhận.

Lưu code, log, config, metrics và checkpoint ở thư mục bền vững như `/user-data` trên server đã cấp. Giữ các job dài trong phiên `tmux`. Ghi phiên bản code và môi trường cài đặt cùng với kết quả để phân biệt run lặp với run thay đổi thiết lập.

### Tracking W&B trên GPU

Cài PyTorch tương thích driver trước, rồi cài thêm tracking bằng `python -m pip install -e '.[dev,tracking]'`. Trong phiên `tmux` trên server, dùng key mới trong biến môi trường. Lệnh `read -rs` đọc key trực tiếp, không hiện trên màn hình. Dán key rồi nhấn Enter.

```bash
read -rs WANDB_API_KEY; export WANDB_API_KEY
export WANDB_PROJECT=temporal-icl
set -o pipefail
python run.py train --output /user-data/temporal-icl/smoke --rho 0.9 --coupling 0.9 --steps 5 --device cuda --eval-tasks 32
python run.py pilot --root /user-data/temporal-icl/pilot --steps 10000 --device cuda --deadline-seconds 43200 2>&1 | tee -a /user-data/temporal-icl/pilot.log
```

Mỗi lần train ghi mean của metric ở checkpoint và số liệu thời gian/VRAM lên W&B. Các mảng theo từng task và trọng số vẫn nằm ở thư mục run. Cùng thư mục đầu ra dùng lại run ID khi resume. Đặt `WANDB_MODE=offline` để lưu tracking cục bộ, hoặc bỏ `WANDB_PROJECT` để chạy chỉ với artifact local. `--deadline-seconds` là giới hạn mềm theo lần gọi, và có thể dừng ở checkpoint trước khi đủ số bước.

### Đo hiệu năng trên server

```bash
cat /sys/fs/cgroup/cpu.max
nvidia-smi
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmark_server.py --threads 1 --precision fp32 --batch 64
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python benchmark_server.py --threads 3 --precision fp32 --batch 64
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmark_server.py --threads 1 --precision bf16 --batch 64
```

Benchmark chạy đúng bước train, warmup trước khi đo và đồng bộ CUDA ở đầu/cuối cửa sổ. Đọc `updates_s` và `prompts_s` cùng `cpu_cores_mean` và peak VRAM của PyTorch. Đối chiếu với thời gian thực của pilot, vốn gồm cả khởi động, đánh giá và checkpoint. Chạy các cấu hình lặp lại khi GPU rảnh để kiểm tra độ ổn định. Giữ batch và precision như nhau giữa các nhánh của pilot xác nhận. So batch lớn hơn bằng cùng tổng số prompt và báo riêng số update, vì đổi batch cũng đổi động lực học. Dữ liệu sinh trực tiếp trên GPU nên không cần tăng số DataLoader worker.

Đo ngày 13/12/2026 trên `ws-phieu-529`, khi pilot cùng dùng GPU: quota CPU tương đương 3 core. Mỗi cấu hình đo 150 update sau 30 warmup, hai lượt trong cùng process (`python benchmark_server.py --matrix`). Median hai lượt:

| Luồng CPU | Precision | Batch | Update/s | Prompt/s | Peak VRAM PyTorch |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | FP32 | 64 | 129 | 8.260 | 161 MiB |
| 3 | FP32 | 64 | 149 | 9.558 | 161 MiB |
| 1 | BF16 | 64 | 132 | 8.460 | 133 MiB |
| 3 | BF16 | 64 | 128 | 8.204 | 133 MiB |
| 1 | BF16 | 128 | 129 | 16.451 | 218 MiB |

Lượt FP32/1 luồng đầu chỉ đạt 98 update/s trong khi lượt sau đạt 160, cho thấy nhiễu lớn khi hai job chia GPU. Vì vậy chưa kết luận 3 luồng nhanh hơn 1; hai lượt BF16 gần bằng nhau giữa 1 và 3 luồng. Batch 128 tăng thông lượng prompt nhưng giảm số update trên cùng ngân sách prompt và có thể đổi kết quả khoa học. Giữ nguyên cấu hình pilot, chỉ cân nhắc batch lớn cho nghiên cứu tiếp sau thử nghiệm công bằng theo prompt và seed. Các số VRAM là peak allocator PyTorch của benchmark, không phải tổng mức dùng card hay giới hạn phân vùng GPU.

## Tài liệu liên quan

- Garg et al. đặt nền hồi quy synthetic và so sánh các estimator trong context. [Bài báo](https://arxiv.org/abs/2208.01066) · [Code gốc](https://github.com/dtsip/in-context-learning)
- Letey et al. đã tách tương quan trong context khỏi tương quan query và phân tích độ dài context hiệu dụng. Phần cần kiểm tra thêm ở đây là quỹ đạo học dưới can thiệp lúc train và các đối chứng Bayes/innovation. [Bài báo](https://arxiv.org/html/2607.03660v1)
