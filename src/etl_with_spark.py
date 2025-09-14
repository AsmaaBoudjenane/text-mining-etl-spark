# src/etl_with_spark.py
import os
import re
import shutil
import chardet
import pandas as pd
from bs4 import BeautifulSoup

# NLTK stopwords (try to download if missing)
try:
    import nltk
    nltk.data.find("corpora/stopwords")
except Exception:
    import nltk
    nltk.download("stopwords", quiet=True)

try:
    from nltk.corpus import stopwords
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    # fallback small stopword set
    STOP_WORDS = {
        "the","and","a","an","in","on","for","with","is","it","this","that","of","to","be","are","was","were"
    }

# PySpark imports (kept inside functions where appropriate)
from pyspark.sql import SparkSession
from pyspark.sql.functions import udf, col, size, split, length, regexp_replace
from pyspark.sql.types import StringType

# ---- Standalone UDF function (top-level so Spark can pickle it) ----
def preprocess_text_standalone(text: str) -> str:
    """Top-level text preprocessor for Spark UDF (picklable)."""
    if text is None or text == "":
        return ""
    try:
        text = str(text).lower()
        text = re.sub(r"[^a-zA-Z\s]", " ", text)
        tokens = text.split()
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
        return " ".join(tokens)
    except Exception:
        return ""

# Create UDF once at module-level
preprocess_udf = udf(preprocess_text_standalone, StringType())


class ETLProcessorWithSpark:
    """ETL: extract documents from RAR, process reviews with Spark (with pandas fallback)."""

    def __init__(self, spark_app_name="ReviewsETL", driver_memory="4g", executor_memory="4g"):
        # Create Spark session
        self.spark = SparkSession.builder \
            .appName(spark_app_name) \
            .config("spark.driver.memory", driver_memory) \
            .config("spark.executor.memory", executor_memory) \
            .config("spark.sql.adaptive.enabled", "true") \
            .getOrCreate()
        print(" Spark session started")

    # Pandas preprocessor (class method for interactive use)
    def preprocess_text(self, text: str) -> str:
        if pd.isna(text) or text is None:
            return ""
        text = str(text).lower()
        text = re.sub(r"[^a-zA-Z\s]", " ", text)
        try:
            # Prefer nltk tokenization if available
            from nltk.tokenize import word_tokenize
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
        return " ".join(tokens)

    def detect_encoding(self, file_path: str) -> str:
        try:
            with open(file_path, "rb") as f:
                result = chardet.detect(f.read())
            return result.get("encoding", "utf-8")
        except Exception:
            return "utf-8"

    def extract_from_rar(self, rar_path: str) -> pd.DataFrame:
        """Extract .txt/.html from rar and preprocess. Returns pandas DataFrame."""
        documents_data = []
        temp_dir = "temp_extracted"
        os.makedirs(temp_dir, exist_ok=True)

        try:
            import rarfile
            with rarfile.RarFile(rar_path) as rar:
                for filename in rar.namelist():
                    if filename.endswith((".txt", ".html")):
                        try:
                            rar.extract(filename, temp_dir)
                            filepath = os.path.join(temp_dir, filename)
                            encoding = self.detect_encoding(filepath)
                            with open(filepath, "r", encoding=encoding, errors="ignore") as fh:
                                content = fh.read()
                                if filename.endswith(".html"):
                                    content = BeautifulSoup(content, "html.parser").get_text()
                                processed = self.preprocess_text(content)
                                title = (content.splitlines()[0][:100]) if content else filename
                                documents_data.append({
                                    "filename": filename,
                                    "title": title,
                                    "original_content": content,
                                    "processed_content": processed,
                                    "file_type": "html" if filename.endswith(".html") else "txt",
                                    "word_count": len(content.split()) if content else 0,
                                    "processed_word_count": len(processed.split()) if processed else 0
                                })
                        except Exception as e:
                            print(f"Error processing file {filename}: {e}")
        except ImportError:
            print(" rarfile not installed: creating example documents instead.")
            for i in range(10):
                sample = f"Sample document {i} content with machine learning and data analysis topics."
                documents_data.append({
                    "filename": f"sample_{i}.txt",
                    "title": f"Sample Document {i}",
                    "original_content": sample,
                    "processed_content": self.preprocess_text(sample),
                    "file_type": "txt",
                    "word_count": len(sample.split()),
                    "processed_word_count": len(self.preprocess_text(sample).split())
                })
        except Exception as e:
            print(f" Error opening rar: {e}")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        return pd.DataFrame(documents_data)

    def process_reviews_with_spark(self, csv_path: str) -> pd.DataFrame | None:
        """
        Read reviews CSV with Spark, preprocess via UDF, compute stats and return pandas DataFrame.
        If Spark fails, fallback to pandas.
        """
        try:
            if not os.path.exists(csv_path):
                # create an example CSV to let the pipeline run
                print(f" {csv_path} not found: creating sample dataset.")
                sample_reviews = pd.DataFrame({
                    "review": [
                        "This product is excellent, very good quality",
                        "Bad quality, not recommended at all",
                        "Average product, could be better",
                    ] * 20
                })
                os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
                sample_reviews.to_csv(csv_path, sep=";", index=False)

            spark_df = self.spark.read.format("csv") \
                .option("header", "true") \
                .option("sep", ";") \
                .option("inferSchema", "true") \
                .option("encoding", "utf-8") \
                .load(csv_path)

            if "review" not in spark_df.columns:
                print("❌ 'review' column not found in CSV")
                return None

            cleaned = spark_df.filter(col("review").isNotNull() & (col("review") != ""))

            processed = cleaned.withColumn("processed_review", preprocess_udf(col("review")))

            processed = processed.withColumn(
                "word_count",
                size(split(regexp_replace(col("review"), "[^a-zA-Z\\s]", ""), "\\s+"))
            ).withColumn(
                "processed_word_count",
                size(split(col("processed_review"), "\\s+"))
            ).withColumn(
                "char_count",
                length(col("review"))
            )

            # show small sample and stats (on driver)
            print(" Spark sample:")
            processed.show(3, truncate=True)

            stats = processed.selectExpr(
                "count(*) as total",
                "avg(word_count) as avg_words",
                "min(word_count) as min_words",
                "max(word_count) as max_words"
            ).collect()[0]
            print(f"Reviews: {stats['total']} | avg words: {stats['avg_words']:.2f}")

            return processed.toPandas()

        except Exception as e:
            print(" Spark processing failed, falling back to pandas:", e)
            try:
                df = pd.read_csv(csv_path, sep=";", encoding="utf-8")
                if "review" not in df.columns:
                    print("'review' column missing in pandas fallback.")
                    return None
                df["processed_review"] = df["review"].astype(str).apply(self.preprocess_text)
                df["word_count"] = df["review"].astype(str).apply(lambda x: len(x.split()) if pd.notna(x) else 0)
                df["processed_word_count"] = df["processed_review"].apply(lambda x: len(x.split()))
                return df
            except Exception as e2:
                print("❌ Pandas fallback failed:", e2)
                return None

    def save_to_excel(self, documents_df: pd.DataFrame, reviews_df: pd.DataFrame | None, output_path: str):
        try:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
                documents_df.to_excel(writer, sheet_name="Documents", index=False)
                if reviews_df is not None:
                    reviews_df.to_excel(writer, sheet_name="Reviews", index=False)
            print(f"✅ Saved processed data to {output_path}")
        except Exception as e:
            print("❌ Error saving excel:", e)

    def close_spark(self):
        try:
            self.spark.stop()
            print("✅ Spark stopped")
        except Exception:
            pass
