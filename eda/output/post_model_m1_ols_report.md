# Báo Cáo Kiểm Định Sau Khi Có Model — M1 OLS baseline (`m1_ols`)

- **File dữ liệu nguồn:** `D:\uni-2026\ML-Lab-1\dataset\processed\vietnam_real_estates_clean.parquet`
- **Mô tả model:** Plain linear regression: median-imputed, scaled numerics, one-hot categoricals, has_project.
- **Thang kiểm định phần dư:** `raw (price_billion)`

## 1. Đánh giá Tổng quát hóa (Đơn vị: tỷ VND)

| Tập | MAE (tỷ) | RMSE (tỷ) | $R^2$ | MAPE (%) |
|---|---:|---:|---:|---:|
| **Train** | 2.183 | 5.091 | 0.5950 | 28.00% |
| **Test** | 2.198 | 5.100 | 0.7718 | 28.44% |

## 2. Kiểm định Giả định Gauss–Markov (#2–#5) trên Train

| Giả định | Chỉ số kiểm định | Kết quả |
|---|---|---|
| **GM #2: Phương sai đồng nhất** | Tỷ lệ `std(e)` qua 10 deciles Fitted; Breusch–Pagan | **11.23x** (IQR: 6.56x); BP LM=11493.74 (p=0.00e+00) |
| **GM #3: Độc lập / Thời gian** | Durbin–Watson (sắp theo `published_at`); Biên độ mean resid tháng | DW = **1.9140**; mean tháng ∈ `[-1.115, +0.735]` |
| **GM #4: $Cov(x_j, \epsilon)=0$** | Spearman(area, e) / Spearman(days, e) | area: `-0.1850`, time: `+0.2514` |
| **GM #5: Phần dư chuẩn** | Skewness, Excess Kurtosis, Jarque–Bera, % $\|z\| > 3$ | skew=**11.033**, kurt=**352.04**, JB p=0.00e+00, `|z|>3`: **1.048%** |

## 3. Suy diễn, Leverage & Cook's Distance

- **Adjusted $R^2$:** `0.5948` | **AIC:** `543,544.4` | **BIC:** `543,901.5` | **Condition #:** `2198.71`
- **High Leverage** ($h_{ii} > 2p/n = 0.00085$): **2,348** dòng (trong đó **1** dòng có $h_{ii} = 1.0$).
- **Cook's Distance:** $D_i > 4/n$: **1,948** dòng | $D_i > 0.5$: **4** | $D_i > 1.0$: **3** | Max finite $D_i$ = **2.4426**.

### Top 10 điểm ảnh hưởng mạnh nhất (Cook's Distance cao nhất trên Train)

| Quận | DT (m²) | PN | WC | Giá thực (tỷ) | Dự báo (tỷ) | Leverage | Cook's D | Dự án / Phường |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Thanh Xuân | 5500.0 | - | - | 346.50 | 468.42 | 0.12421 | 2.4426 | Golden West |
| Thanh Xuân | 5500.0 | - | - | 346.50 | 468.42 | 0.12421 | 2.4426 | Golden West |
| Thanh Xuân | 5500.0 | - | - | 346.50 | 466.93 | 0.12468 | 2.3950 | Nhân Chính |
| Hoài Đức | 3952.0 | - | - | 223.00 | 334.56 | 0.06414 | 0.9248 | Gemek Tower |
| Hoàn Kiếm | 510.0 | 3 | 4 | 300.00 | 61.55 | 0.00307 | 0.1784 | - |
| Cầu Giấy | 2400.0 | 6 | 4 | 120.00 | 208.03 | 0.02015 | 0.1650 | Bamboo Airways Tower |
| Hoàng Mai | 700.0 | 20 | 30 | 23.50 | 95.39 | 0.02944 | 0.1639 | HH1 Linh Đàm |
| Hoàn Kiếm | 400.0 | 10 | 5 | 265.00 | 51.92 | 0.00336 | 0.1557 | - |
| Hoàn Kiếm | 510.0 | 3 | 4 | 270.00 | 63.04 | 0.00306 | 0.1338 | T-Place |
| Cầu Giấy | 1362.0 | 3 | 2 | 10.90 | 117.72 | 0.00682 | 0.0801 | Vimeco I - Phạm Hùng |

## 4. Phân tích Sai số theo Phân khúc Giá (Test — tỷ VND)

| Khoảng giá | Số mẫu | MAE (tỷ) | RMSE (tỷ) | MAPE (%) | Bias (mean $y - \hat{y}$) |
|---|---:|---:|---:|---:|---:|
| <4 tỷ | 3,369 | 1.472 | 2.221 | 49.41% | -0.432 |
| 4–7 tỷ | 9,231 | 1.540 | 2.333 | 28.50% | -0.789 |
| 7–12 tỷ | 6,731 | 1.774 | 2.700 | 19.85% | -0.503 |
| 12–25 tỷ | 2,491 | 3.556 | 4.472 | 21.60% | +1.756 |
| >25 tỷ | 477 | 18.960 | 29.473 | 35.84% | +17.587 |

## 5. Biểu đồ đã sinh

- `eda/output/figures/post_model/m1_ols_diagnostics.png`
- `eda/output/figures/post_model/m1_ols_resid_vs_features.png`
