# Báo Cáo Kiểm Định Sau Khi Có Model — M2 Log-target OLS (`m2_log_target`)

- **File dữ liệu nguồn:** `dataset/processed/vietnam_real_estates_clean.parquet`
- **Mô tả model:** Log-target OLS with Duan smearing: log(area), median-imputed log1p(rooms), mode-referenced & rare-grouped district one-hot, has_project (drops house_direction).
- **Thang kiểm định phần dư:** `log(price_billion)`

## 1. Đánh giá Tổng quát hóa (Đơn vị: tỷ VND)

| Tập | MAE (tỷ) | RMSE (tỷ) | $R^2$ | MAPE (%) |
|---|---:|---:|---:|---:|
| **Train** | 1.930 | 5.119 | 0.6630 | 22.75% |
| **Test** | 1.928 | 4.723 | 0.6217 | 22.46% |

## 2. Kiểm định Giả định Gauss–Markov (#2–#5) trên Train

| Giả định | Chỉ số kiểm định | Kết quả |
|---|---|---|
| **GM #2: Phương sai đồng nhất** | Tỷ lệ `std(e)` qua 10 deciles Fitted; Breusch–Pagan | **1.55x** (IQR: 1.61x); BP LM=6851.21 (p=0.00e+00) |
| **GM #3: Độc lập / Thời gian** | Durbin–Watson (sắp theo `published_at`); Biên độ mean resid tháng | DW = **1.8020**; mean tháng ∈ `[-0.149, +0.075]` |
| **GM #4: $Cov(x_j, \epsilon)=0$** | Spearman(area, e) / Spearman(days, e) | area: `-0.0085`, time: `+0.2954` |
| **GM #5: Phần dư chuẩn** | Skewness, Excess Kurtosis, Jarque–Bera, % $\|z\| > 3$ | skew=**0.265**, kurt=**5.04**, JB p=0.00e+00, `|z|>3`: **0.888%** |

## 3. Suy diễn, Leverage & Cook's Distance

- **Adjusted $R^2$:** `0.7459` | **AIC:** `27,547.6` | **BIC:** `27,782.6` | **Condition #:** `51.09`
- **High Leverage** ($h_{ii} > 2p/n = 0.00056$): **6,195** dòng (trong đó **0** dòng có $h_{ii} = 1.0$).
- **Cook's Distance:** $D_i > 4/n$: **5,089** dòng | $D_i > 0.5$: **0** | $D_i > 1.0$: **0** | Max finite $D_i$ = **0.0298**.

### Top 10 điểm ảnh hưởng mạnh nhất (Cook's Distance cao nhất trên Train)

| Quận | DT (m²) | PN | WC | Giá thực (tỷ) | Dự báo (tỷ) | Leverage | Cook's D | Dự án / Phường |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Ba Vì | 45.0 | - | - | 11.90 | 1.45 | 0.01256 | 0.0298 | - |
| Quốc Oai | 109.0 | 3 | 3 | 1.00 | 3.52 | 0.01259 | 0.0096 | Phú Cát |
| Quốc Oai | 80.0 | 2 | 2 | 0.80 | 2.53 | 0.01255 | 0.0080 | Phú Cát |
| Sơn Tây | 129.0 | 3 | 2 | 10.00 | 3.84 | 0.01258 | 0.0065 | - |
| Chương Mỹ | 36.5 | - | - | 4.00 | 1.55 | 0.01264 | 0.0064 | - |
| Sóc Sơn | 61.0 | 2 | 1 | 4.40 | 1.75 | 0.01258 | 0.0060 | Kim Lũ |
| Hoàn Kiếm | 178.0 | 3 | 2 | 169.00 | 19.89 | 0.00225 | 0.0054 | Hàng Bài |
| Hoàn Kiếm | 178.0 | 3 | 2 | 168.00 | 19.89 | 0.00225 | 0.0054 | Cửa Nam |
| Mê Linh | 62.0 | 2 | 2 | 0.91 | 2.28 | 0.01252 | 0.0050 | Khu đô thị Kim Hoa |
| Mê Linh | 64.0 | - | - | 0.94 | 2.35 | 0.01252 | 0.0049 | Chung cư Rosa Garden |

## 4. Phân tích Sai số theo Phân khúc Giá (Test — tỷ VND)

| Khoảng giá | Số mẫu | MAE (tỷ) | RMSE (tỷ) | MAPE (%) | Bias (mean $y - \hat{y}$) |
|---|---:|---:|---:|---:|---:|
| <4 tỷ | 3,490 | 1.029 | 1.423 | 34.09% | -0.836 |
| 4–7 tỷ | 9,001 | 1.132 | 1.578 | 20.92% | -0.687 |
| 7–12 tỷ | 6,828 | 1.571 | 2.127 | 17.33% | -0.133 |
| 12–25 tỷ | 2,488 | 3.833 | 4.785 | 23.30% | +2.336 |
| >25 tỷ | 492 | 18.179 | 27.796 | 35.15% | +16.388 |

## 5. Biểu đồ đã sinh

- `eda/output/figures/post_model/m2_log_target_diagnostics.png`
- `eda/output/figures/post_model/m2_log_target_resid_vs_features.png`
