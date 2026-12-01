"""Model 2 — Log-target OLS (owner: L3-repro).

TODO (owner): implement build_model() following src/models/m1_ols.py.
Idea: house prices are right-skewed, so fit OLS on log(price) instead of price.
Hint: sklearn.compose.TransformedTargetRegressor(func=np.log, inverse_func=np.exp)
keeps predictions in tỷ VND so metrics stay comparable with the other models.
In the report: show the skew before/after, and explain how a coefficient now means
"% change in price" instead of "tỷ change in price".
"""
NAME = "M2 Log-target OLS"
DESCRIPTION = "TODO"


def build_model():
    raise NotImplementedError("Model 2 not implemented yet")
