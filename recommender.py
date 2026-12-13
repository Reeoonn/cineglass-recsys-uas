"""Logika rekomendasi film. Dimuat SEKALI saat aplikasi web start."""
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity

ARTIFACT_PATH = "movie_recommender_artifacts.joblib"

_DATA = joblib.load(ARTIFACT_PATH)
DF = _DATA["df_movies"].reset_index(drop=True)      # posisi baris = baris di X_HYBRID
X_HYBRID = _DATA["X_hybrid"]
KNN = NearestNeighbors(metric="cosine", algorithm="brute").fit(X_HYBRID)

_TODAY = pd.Timestamp.today().normalize()
DF["is_released"] = ~(DF["release_date"] > _TODAY)   # tanggal kosong dianggap sudah rilis

_ID_TO_POS = {int(i): pos for pos, i in enumerate(DF["id"])}


def _jsonable(row: dict) -> dict:
    """Ubah NaN / NaT / numpy type menjadi tipe Python biasa agar aman di jsonify."""
    out = {}
    for k, v in row.items():
        if isinstance(v, pd.Timestamp) and not pd.isna(v):
            out[k] = v.strftime("%Y-%m-%d")
        elif v is None or v is pd.NA or (not isinstance(v, (str, bool)) and pd.isna(v)):
            out[k] = None
        elif isinstance(v, np.generic):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def _format(row: pd.Series, similarity=None) -> dict:
    d = _jsonable(row.to_dict())
    d["status"] = "Rilis" if row["is_released"] else "Coming soon"
    d["rating_display"] = f"{row['vote_average']:.1f}" if row["has_rating"] else "Belum ada rating"
    if similarity is not None:
        d["similarity"] = round(float(similarity) * 100, 1)
    return d


def search_titles(keyword: str, limit: int = 10) -> list:
    """Autocomplete. regex=False agar karakter seperti ( [ tidak menyebabkan error."""
    keyword = (keyword or "").strip()
    if not keyword:
        return []
    mask = DF["title"].str.contains(keyword, case=False, na=False, regex=False)
    res = DF[mask].sort_values("popularity", ascending=False).head(limit)
    return [{"id": int(r.id), "title": r.title,
             "release_year": None if pd.isna(r.release_year) else int(r.release_year)}
            for r in res.itertuples()]


def recommend(movie_id: int, mode: str = "knn", top_n: int = 6, exclude_upcoming: bool = False):
    """Return (film_terpilih, daftar_rekomendasi). (None, []) jika id tidak ditemukan."""
    pos = _ID_TO_POS.get(int(movie_id))
    if pos is None:
        return None, []

    selected = _format(DF.iloc[pos])
    ok = DF["is_released"].to_numpy() if exclude_upcoming else np.ones(len(DF), dtype=bool)

    if mode == "knn":
        n = min(len(DF), top_n * 5 + 1)
        dist, ind = KNN.kneighbors(X_HYBRID[pos], n_neighbors=n)
        picked = [(i, 1 - d) for i, d in zip(ind[0], dist[0]) if i != pos and ok[i]][:top_n]

    elif mode == "cluster":
        cand = np.where((DF["cluster"].to_numpy() == DF.at[pos, "cluster"]) & ok)[0]
        cand = cand[cand != pos]
        sims = cosine_similarity(X_HYBRID[pos], X_HYBRID[cand]).ravel()
        order = np.argsort(-sims)[:top_n]
        picked = [(cand[o], sims[o]) for o in order]

    elif mode == "segment_top":
        seg = DF[(DF["cluster"] == DF.at[pos, "cluster"]) & DF["has_rating"] & ok]
        seg = seg[seg.index != pos].sort_values(["weighted_rating", "popularity"], ascending=False).head(top_n)
        picked = [(i, None) for i in seg.index]

    else:
        raise ValueError("mode harus 'knn', 'cluster', atau 'segment_top'")

    return selected, [_format(DF.iloc[i], s) for i, s in picked]
