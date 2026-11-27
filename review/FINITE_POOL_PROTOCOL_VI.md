# Thí nghiệm pool task hữu hạn: retrieval, learning và nhớ nhiễu

Ngày thiết lập: 28/11/2026. Nhánh: `experiment/finite-w-pool`.

## Đối chiếu các tài liệu trong thư mục

1. **Raventós et al., Pretraining task diversity and the emergence of non-Bayesian
   in-context learning for regression**, arXiv:2306.15063v2, Sec. 2, Figs. 2–4,
   Appendices B/D. Lấy M vector Gaussian một lần, pretraining dùng phân phối đều
   trên pool; mỗi prompt vẫn lấy x và noise mới. Đánh giá riêng task trong pool
   và task Gaussian mới. M tăng có thể chuyển từ discrete-prior retrieval sang
   learning; số prompt/task và thời gian train cũng ảnh hưởng. Paper dùng regression,
   không chứng minh hiện tượng tương tự cho classification của repo này.
2. **In-Context Benign Overfitting: A Feature-Selection Model in In-Context Linear
   Regression**, Sec. 2, Fig. 2 và Appendix I. Pool M task hữu hạn, N prompt train
   hữu hạn; predictor linear attention với feature selection và nghiệm least squares /
   minimum norm. Định nghĩa benign overfitting ở cấp task: model lớn hơn giảm ID risk
   trong khi giữ OOD risk tốt. Đây là mô hình/thiết lập khác GPT-2 và fresh prompts
   mỗi update của repo. Thay đổi số chiều dữ liệu không tương đương scale model.
3. **Frei & Vardi, Trained Transformer Classifiers Generalize and Exhibit Benign
   Overfitting In-Context**, Assumption 3.1, Theorem 4.2 và Appendix E. Tập pretraining
   hữu hạn B sequence/task từ Gaussian mixture với mean trên mặt cầu, full-batch GD,
   không có label flip khi pretrain. Test mới có thể có label flip. Khái niệm nhớ
   nhãn nhiễu trong context khác với nhớ task trong pool. Không phải cùng Gaussian
   weight-pool / online-prompt protocol của Raventós.
4. **bo.pdf**, Eqs. (7)–(13): đề cương của repo dùng Gaussian decision boundary,
   AR(1) features, noisy meta-training và self-query. Bản cũ yêu cầu fresh/disjoint
   tasks. Thí nghiệm pool mới mở rộng điều này có chủ đích: OOD vẫn dùng task mới;
   ID dùng lại pool để đo retrieval. Không sửa PDF gốc.

Thí nghiệm dưới đây là một mở rộng thực nghiệm, không phải tái lập nguyên bản
bất kỳ theorem nào của ba paper. Pool hữu hạn không bảo đảm benign overfitting.

## Thiết lập và đối chứng

- Giữ classification của bo.pdf: w ~ N(0,I/d), d=20, m=40, eta=.1, bias=0;
  cùng corruption khi train/eval. Đây không phải Gaussian mixture của Frei–Vardi.
- Mỗi run khởi tạo pool w đúng một lần bằng generator riêng: pool_seed=2000003+seed.
  Lấy chỉ số đều **có hoàn lại**, kể cả M nhỏ hơn batch size. x/noise sinh mới mỗi
  update. Pool không lưu prompt/noise. Pool seed tách khỏi model/data RNG.
- Cùng seed dùng cùng pool giữa các rho và model capacities; các pool nhỏ là prefix
  của pool lớn cho các kích thước trong grid. Seed 0/1/2 thay cả init/data và pool,
  nên độ lệch giữa seed bao gồm cả ba nguồn, không tách riêng chúng.
- Đối chứng fresh: num_tasks=null, Gaussian w mới mỗi prompt như code trước.
- Tiny: embedding64/layers3/heads2. Micro: 32/2/2. Small: 128/6/4. Giữ d,m và
  phân phối dữ liệu khi scale model. Đây là ablation capacity thực nghiệm; không
  phải feature-selection p của paper lý thuyết.
- Adam LR=1e-4, weight_decay=0, batch64, 100000 updates, FP32 SDPA, deterministic,
  tắt TF32/AMP. Cùng ngân sách 6.4 triệu prompt/run; kỳ vọng prompt/task = 6.4e6/M.
  Không giữ đồng thời cả tổng prompt và prompt/task khi thay M. Không chọn checkpoint
  theo kết quả OOD; báo learning curves và final checkpoint.

Grid `full`: M={16,64,256,1024,4096,fresh} x rho={0,.3,.6,.9} x seeds={0,1,2}
= 72 tiny runs; thêm micro/small tại M=256, rho={0,.9}, cả 3 seeds = 12 runs.
Tổng **84 runs**. Grid `core` bỏ M64/1024, tổng 60 runs.

Scheduler ưu tiên M16/256/4096/fresh tại rho0/.9 với đủ seeds, rồi capacity,
sau đó các rho giữa và bổ sung M64/1024. Ngân sách và tiến độ thực xem `status.json`;
run pending không được xem là đã chạy. Nếu hết phiên GPU, tiếp tục từ /user-data.

## Đánh giá

- **OOD/learning:** w Gaussian mới, seed eval=1000003; cùng bộ task/innovations giữa
  các run. Metadata task_distribution=fresh. Task mới gần như chắc chắn không trùng
  pool dưới prior liên tục. Đây là OOD theo danh tính task, không phải đổi marginal
  Gaussian hay đổi rho.
- **ID/retrieval:** w lấy từ pool thực sự đã lưu trong state.pt; x/noise/prompt mới,
  cùng eval seed. Không tái tạo pool để thay thế checkpoint. Không dùng prompt train
  làm test. Mỗi prompt là mẫu độc lập có điều kiện trên pool.
- Cả hai: clean/noisy query error, query BCE, BCE trung bình prefix, self-query
  memorization error, accuracy trên corrupted labels, leave-one-out, baseline copy
  và averaging classifier. Accuracy subset có thể null nếu không có ví dụ corrupted.
- Baseline discrete-pool posterior: tính tổng likelihood trên **toàn bộ** pool bằng
  FP64/log-sum-exp, chunk theo M. Đây là Bayes classifier và conditional Bayes clean
  risk chỉ trên **ID**. Báo `id_bayes_clean_risk`, `id_clean_excess_risk`.
  Trên OOD cùng classifier chỉ là retrieval baseline dùng prior không khớp.
- `clean_excess_risk_estimate` trên OOD vẫn null mặc định; Gaussian-prior Bayes không
  được thay bằng pool Bayes hay clean error. Importance sampling tùy chọn vẫn chỉ
  là xấp xỉ và phải kiểm tra ESS. Không kết luận near-Bayes OOD từ null này.
- Eval cuối 1024 prompts/nhánh; checkpoint curves tại các step index 10000/30000/60000
  dùng 256 prompts/nhánh. Step bắt đầu 0, nên cập nhật thực = step+1; final=100000.
  Dùng SE theo prompt và SD giữa training seeds riêng biệt; không trộn hai loại.
- ID tốt + OOD tốt là bằng chứng cho giả thuyết task-level. Self-query nhớ noise +
  clean generalization tốt là bằng chứng riêng theo tiêu chí context-level. Copy
  baseline giúp thấy self-query riêng lẻ không đủ. Không tự động gắn nhãn "benign".

## Chạy và lưu trữ

Tất cả code, Python, cache và checkpoint đặt trong `/user-data`. Dependency dùng
`uv sync --locked` với Python3.12, PyTorch CUDA13.2 từ uv.lock; không dùng env mặc
định Python3.13 của server. Chạy GPU acceptance và smoke trước grid chính.

```bash
cd /user-data/benign-overfitting-icl
export UV_CACHE_DIR=/user-data/.cache/uv
export UV_PYTHON_INSTALL_DIR=/user-data/.local/share/uv/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg
uv sync --locked
uv run --locked pytest --require-cuda -q
uv run --locked python scripts/pool_sweep.py generate --root experiments/pool_sweep --grid full
uv run --locked python scripts/pool_sweep.py run --root experiments/pool_sweep --workers 1
```

Run scheduler trong tmux để tách khỏi SSH; có process lock tránh chạy trùng queue.
`--deadline 2026-11-29T18:00:00+07:00` ngừng nhận run mới sau mốc đó, run đang chạy
được hoàn tất. SIGTERM/SIGINT cũng chỉ ngừng nhận run mới. Không tự kill job khác.
Nếu worker lỗi, ngừng dispatch để điều tra; checkpoint/pending giữ nguyên. Lệnh run
lặp lại resume stable directory, bỏ qua run completed. Giữ nguyên code/runtime cho
exact resume; manifest có source hash và config đã resolve. Tạo root mới nếu đổi code.

Mỗi run có config.yaml, training_metrics.jsonl, state.pt (gồm pool/RNG/optimizer),
archival model checkpoints, phase2_metrics*.json, completed.json. Cấp experiment có
manifest.json, status.json, logs/, results.csv, seed_summary.json, task_diversity.png,
capacity.png, learning_curves.png. Biểu đồ ghi n seeds; không coi nhóm chưa đủ seed
là hoàn chỉnh. Fresh control không có ID vì không có training pool hữu hạn.

Không ghi đè config trước khi kiểm tra checkpoint khi resume. Cache eval được ràng
buộc theo checkpoint/config/protocol/settings/pool hash. Source snapshot dùng khi
chạy phải được lưu cùng manifest. Các PDF nguồn không được upload lên GitHub.

## Kiểm tra trên server

- Server thực tế: `ws-phieu-447`, NVIDIA RTX PRO 6000 Blackwell Max-Q, slice VRAM 24GB.
- Python3.12.16, torch2.15.0+cu132, transformers5.22.1; `uv sync --locked` thành công.
- GPU acceptance: **80 passed**, 13.80s, `uv run --locked pytest --require-cuda -q`.
  Có test thật cho pool nhỏ hơn batch, flip/probit/Markov resume bitwise, checkpoint
  roundtrip, ID/OOD cache, posterior hai task analytic và SDPA/eager parity.
- Sửa guard sớm cho cấu hình regression đồng thời finite task pool và finite seeded
  examples: hai chế độ này vốn bị `Task.__init__` cấm kết hợp. Thêm test rejection;
  test resume riêng cho các chế độ hợp lệ vẫn giữ nguyên.
- Lưu log GPU acceptance và kết quả benchmark cùng thư mục experiment trên server.
  Benchmark 500 updates chỉ kiểm tra vận hành/tốc độ, không dùng làm kết quả khoa học.
