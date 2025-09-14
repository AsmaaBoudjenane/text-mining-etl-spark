# scripts/main_etl_with_spark.py
import os
import sys


PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJ_ROOT)

# optional for Colab users / local findspark usage
try:
    import findspark
    findspark.init()
except Exception:
    pass

from src.etl_with_spark import ETLProcessorWithSpark
from src.search_system import SearchSystemWithSpark

def main():
    data_dir = os.path.join(PROJ_ROOT, "data")
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    rar_path = os.path.join(raw_dir, "documents.rar")   # put file here or adjust
    csv_path = os.path.join(raw_dir, "reviews.csv")     # put file here or adjust
    processed_xlsx = os.path.join(PROJ_ROOT, "results", "processed_data_with_spark.xlsx")
    os.makedirs(os.path.dirname(processed_xlsx), exist_ok=True)

    etl = ETLProcessorWithSpark()
    try:
        print("### Phase 1: extract documents")
        docs_df = etl.extract_from_rar(rar_path)
        print(f"Extracted {len(docs_df)} documents")

        print("### Phase 2: process reviews")
        reviews_df = etl.process_reviews_with_spark(csv_path)
        if reviews_df is None:
            print("No reviews processed, exiting.")
            return

        etl.save_to_excel(docs_df, reviews_df, processed_xlsx)

    finally:
        etl.close_spark()

    # Analysis / search
    try:
        system = SearchSystemWithSpark(processed_xlsx)
        system.build_search_index()
        results = system.search("machine learning classification", top_k=5)
        print("Search results:", results)
        cluster_keywords = system.analyze_documents(n_clusters=5)
        print("Cluster keywords:", cluster_keywords)
        sentiment_counts = system.analyze_sentiments()
        print("Sentiment counts:\n", sentiment_counts)
        system.visualize_results()
        system.generate_html_report()
    except Exception as e:
        print("⚠️ Analysis failed:", e)

if __name__ == "__main__":
    main()

