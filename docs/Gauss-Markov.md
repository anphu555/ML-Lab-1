### Giả định Gauss-Markov

1. $\{x_i, y_i\}$ là tập mẫu ngẫu nhiên và độc lập.
2. Sai số $\epsilon_i$ có trung bình là $0$ và phương sai giống nhau (*homoskedasticity*); nghĩa là không có phương sai thay đổi (*heteroskedasticity*).

$$
\forall i,\ \mathbb{E}(\epsilon_i) = 0 \text{ và } \operatorname{Var}(\epsilon_i) = \sigma^2 \tag{7.4}
$$

3. Không có tương quan giữa $\epsilon_i$ và $\epsilon_j$ ($i \neq j$).
4. Không có tương quan giữa $x_i$ và $\epsilon_i$.
5. Sai số $\epsilon_i$ tuân theo luật phân phối chuẩn $\mathcal{N}(0, \sigma^2)$ (không bắt buộc)