import pandas as pd


def prepare_input(raw, bundle):
    d = raw.copy()
    d["model"] = d["model"].where(d["model"].isin(bundle["keep_models"]), "Other")
    d = pd.get_dummies(d, columns=bundle["cat_features"], dtype=int)
    d = d.reindex(columns=bundle["columns"], fill_value=0)
    d[bundle["num_features"]] = bundle["scaler"].transform(d[bundle["num_features"]])
    return d