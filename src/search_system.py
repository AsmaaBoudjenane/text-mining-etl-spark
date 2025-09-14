# src/search_system.py
import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# optional sentiment helper
try:
    from textblob import TextBlob
except Exception:
    TextBlob = None


class SearchSystemWithSpark:
    """Search, cluster and visualize documents produced by ETL."""

    def __init__(self, processed_data_path: str):
        if not os.path.exists(processed_data_path):
            raise FileNotFoundError(f"{processed_data_path} not found")
        xls = pd.ExcelFile(processed_data_path)
        self.documents_df = pd.read_excel(xls, "Documents")
        self.reviews_df = pd.read_excel(xls, "Reviews") if "Reviews" in xls.sheet_names else pd.DataFrame()
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        self.document_vectors = None
        self.valid_docs = None
        self.top_terms = None

    def build_search_index(self):
        self.valid_docs = self.documents_df[self.documents_df['processed_content'].fillna('').str.strip() != ""].copy()
        if self.valid_docs.shape[0] == 0:
            print("⚠️ No valid documents to build index.")
            return
        self.document_vectors = self.vectorizer.fit_transform(self.valid_docs['processed_content'])
        # compute top global terms
        feature_names = self.vectorizer.get_feature_names_out()
        mean_scores = self.document_vectors.mean(axis=0).A1
        df_scores = pd.DataFrame({"term": feature_names, "score": mean_scores}).set_index("term")
        self.top_terms = df_scores.sort_values("score", ascending=False).head(50)

    def search(self, query: str, top_k: int = 5):
        if self.document_vectors is None:
            raise RuntimeError("Index not built. Call build_search_index() first.")
        q = " ".join(re.findall(r"\w+", query.lower()))
        qv = self.vectorizer.transform([q])
        sims = cosine_similarity(qv, self.document_vectors).flatten()
        top_idx = sims.argsort()[-top_k:][::-1]
        results = []
        valid = self.valid_docs.reset_index(drop=True)
        for idx in top_idx:
            results.append({
                "filename": valid.loc[idx, "filename"],
                "title": valid.loc[idx, "title"],
                "similarity": float(sims[idx]),
                "preview": (valid.loc[idx, "original_content"] or "")[:300]
            })
        return results

    def analyze_documents(self, n_clusters: int = 5):
        if self.document_vectors is None:
            print("⚠️ Index not built.")
            return {}
        k = min(n_clusters, self.document_vectors.shape[0])
        if k <= 0:
            return {}
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = km.fit_predict(self.document_vectors)
        self.valid_docs['cluster'] = clusters
        cluster_keywords = {}
        features = self.vectorizer.get_feature_names_out()
        for i in range(k):
            idxs = (clusters == i)
            if idxs.sum() == 0:
                continue
            centroid = km.cluster_centers_[i]
            top_features = centroid.argsort()[-10:][::-1]
            keywords = [features[j] for j in top_features]
            cluster_keywords[f"Cluster {i}"] = keywords
        return cluster_keywords

    def analyze_sentiments(self):
        if self.reviews_df is None or self.reviews_df.shape[0] == 0:
            return pd.Series(dtype=int)
        if TextBlob is None:
            print("⚠️ TextBlob not installed, returning neutral counts.")
            return pd.Series(["Neutral"] * len(self.reviews_df)).value_counts()
        def polarity_label(text):
            try:
                p = TextBlob(str(text)).sentiment.polarity
                if p > 0.1: return "Positive"
                if p < -0.1: return "Negative"
                return "Neutral"
            except:
                return "Neutral"
        self.reviews_df['sentiment'] = self.reviews_df['review'].astype(str).apply(polarity_label)
        return self.reviews_df['sentiment'].value_counts()

    def visualize_results(self, output_png="analysis_results_spark.png"):
        plt.figure(figsize=(12, 9))
        # pie of clusters
        plt.subplot(2, 2, 1)
        if 'cluster' in self.valid_docs.columns:
            counts = self.valid_docs['cluster'].value_counts().sort_index()
            counts.plot.pie(autopct="%1.1f%%")
            plt.title("Document Cluster Distribution")
        else:
            plt.text(0.5, 0.5, "No clusters available", ha='center')
        # sentiment bar
        plt.subplot(2, 2, 2)
        if 'sentiment' in self.reviews_df.columns:
            self.reviews_df['sentiment'].value_counts().plot(kind="bar")
            plt.title("Sentiment Distribution")
        else:
            plt.text(0.5, 0.5, "No sentiment data", ha='center')
        # top terms wordcloud
        plt.subplot(2, 2, 3)
        if self.top_terms is not None and not self.top_terms.empty:
            wc = WordCloud(width=800, height=400, background_color="white")
            freqs = self.top_terms['score'].to_dict()
            wc.generate_from_frequencies(freqs)
            plt.imshow(wc, interpolation="bilinear"); plt.axis("off"); plt.title("Top terms")
        else:
            plt.text(0.5, 0.5, "No top terms", ha='center')
        # review length histogram
        plt.subplot(2, 2, 4)
        if 'word_count' in self.reviews_df.columns:
            plt.hist(self.reviews_df['word_count'].dropna(), bins=30)
            plt.title("Review Length distribution")
        else:
            plt.text(0.5, 0.5, "No review lengths", ha='center')

        plt.tight_layout()
        plt.savefig(output_png, dpi=200, bbox_inches='tight')
        print(f"✅ Saved visualization to {output_png}")
        plt.show()

    def generate_html_report(self, out_html="rapport_analyse_spark.html"):
        num_docs = len(self.documents_df)
        num_reviews = len(self.reviews_df)
        avg_words = float(self.reviews_df['word_count'].mean()) if 'word_count' in self.reviews_df.columns else 0.0
        num_clusters = len(self.valid_docs['cluster'].unique()) if 'cluster' in self.valid_docs.columns else 0
        pos = int((self.reviews_df['sentiment'] == 'Positive').sum()) if 'sentiment' in self.reviews_df.columns else 0
        neg = int((self.reviews_df['sentiment'] == 'Negative').sum()) if 'sentiment' in self.reviews_df.columns else 0
        neu = int((self.reviews_df['sentiment'] == 'Neutral').sum()) if 'sentiment' in self.reviews_df.columns else 0

        html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Report</title></head><body>
        <h1>Analysis Report</h1>
        <p>Documents: {num_docs}</p>
        <p>Reviews: {num_reviews}</p>
        <p>Avg words per review: {avg_words:.1f}</p>
        <p>Clusters: {num_clusters}</p>
        <p>Sentiment: Positive={pos}, Neutral={neu}, Negative={neg}</p>
        <p>See generated PNGs for visualizations.</p>
        </body></html>"""
        with open(out_html, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"✅ HTML report written to {out_html}")
