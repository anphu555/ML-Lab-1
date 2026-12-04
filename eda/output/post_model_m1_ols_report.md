# Báo Cáo Kiểm Định Sau Khi Có Model — M1 OLS baseline (`m1_ols`)

- **File dữ liệu nguồn:** `dataset/processed/vietnam_real_estates_clean.parquet`
- **Mô tả model:** Plain linear regression: median-imputed, scaled numerics, one-hot categoricals, has_project.
- **Thang kiểm định phần dư:** `raw (price_billion)`

## 1. Đánh giá Tổng quát hóa (Đơn vị: tỷ VND)

| Tập | MAE (tỷ) | RMSE (tỷ) | $R^2$ | MAPE (%) |
|---|---:|---:|---:|---:|
| **Train** | 2.184 | 5.138 | 0.6605 | 28.10% |
| **Test** | 2.192 | 4.910 | 0.5912 | 28.04% |

## 2. Kiểm định Giả định Gauss–Markov (#2–#5) trên Train

| Giả định | Chỉ số kiểm định | Kết quả |
|---|---|---|
| **GM #2: Phương sai đồng nhất** | Tỷ lệ `std(e)` qua 10 deciles Fitted; Breusch–Pagan | **11.47x** (IQR: 6.56x); BP LM=8782.24 (p=0.00e+00) |
| **GM #3: Độc lập / Thời gian** | Durbin–Watson (sắp theo `published_at`); Biên độ mean resid tháng | DW = **1.9274**; mean tháng ∈ `[-1.101, +0.684]` |
| **GM #4: $Cov(x_j, \epsilon)=0$** | Spearman(area, e) / Spearman(days, e) | area: `-0.1804`, time: `+0.2529` |
| **GM #5: Phần dư chuẩn** | Skewness, Excess Kurtosis, Jarque–Bera, % $\|z\| > 3$ | skew=**11.557**, kurt=**382.55**, JB p=0.00e+00, `|z|>3`: **1.035%** |

## 3. Suy diễn, Leverage & Cook's Distance

- **Adjusted $R^2$:** `0.6604` | **AIC:** `545,167.4` | **BIC:** `545,524.6` | **Condition #:** `2250.06`
- **High Leverage** ($h_{ii} > 2p/n = 0.00085$): **2,286** dòng (trong đó **1** dòng có $h_{ii} = 1.0$).
- **Cook's Distance:** $D_i > 4/n$: **1,896** dòng | $D_i > 0.5$: **5** | $D_i > 1.0$: **4** | Max finite $D_i$ = **4.3482**.

### Top 10 điểm ảnh hưởng mạnh nhất (Cook's Distance cao nhất trên Train)

| Quận | DT (m²) | PN | WC | Giá thực (tỷ) | Dự báo (tỷ) | Leverage | Cook's D | Dự án / Phường |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Thanh Trì | 12446.0 | 3 | 2 | 1120.14 | 1056.91 | 0.39695 | 4.3482 | Nhà ở xã hội Sunrise Home Ngọc Hồi |
| Thanh Xuân | 5500.0 | - | - | 346.50 | 468.42 | 0.07642 | 1.3270 | Golden West |
| Thanh Xuân | 5500.0 | - | - | 346.50 | 468.42 | 0.07642 | 1.3270 | Golden West |
| Thanh Xuân | 5500.0 | - | - | 346.50 | 466.93 | 0.07672 | 1.3006 | Nhân Chính |
| Hoài Đức | 3952.0 | - | - | 223.00 | 334.56 | 0.03967 | 0.5335 | Gemek Tower |
| Hoàn Kiếm | 510.0 | 3 | 4 | 300.00 | 61.55 | 0.00288 | 0.1641 | - |
| Hoàn Kiếm | 400.0 | 10 | 5 | 265.00 | 51.92 | 0.00338 | 0.1540 | - |
| Hoàn Kiếm | 510.0 | 3 | 4 | 270.00 | 63.04 | 0.00288 | 0.1235 | T-Place |
| Cầu Giấy | 2400.0 | 6 | 4 | 120.00 | 208.03 | 0.01251 | 0.0990 | Bamboo Airways Tower |
| Tây Hồ | 120.0 | 30 | - | 56.00 | 9.95 | 0.02629 | 0.0586 | Quảng An |

## 4. Phân tích Sai số theo Phân khúc Giá (Test — tỷ VND)

| Khoảng giá | Số mẫu | MAE (tỷ) | RMSE (tỷ) | MAPE (%) | Bias (mean $y - \hat{y}$) |
|---|---:|---:|---:|---:|---:|
| <4 tỷ | 3,490 | 1.453 | 2.331 | 47.18% | -0.396 |
| 4–7 tỷ | 9,001 | 1.513 | 2.252 | 28.05% | -0.740 |
| 7–12 tỷ | 6,828 | 1.788 | 2.499 | 19.98% | -0.519 |
| 12–25 tỷ | 2,488 | 3.581 | 4.668 | 21.86% | +1.658 |
| >25 tỷ | 492 | 18.453 | 27.650 | 35.47% | +17.063 |

## 5. Biểu đồ đã sinh

- `eda/output/figures/post_model/m1_ols_diagnostics.png`
- `eda/output/figures/post_model/m1_ols_resid_vs_features.png`
