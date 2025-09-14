from setuptools import setup, find_packages

setup(
    name="text-mining-etl-spark",
    version="0.1.0",
    description="ETL and text mining project with Apache Spark, TF-IDF search, clustering, and sentiment analysis.",
    author="Boudjenane Zoubida Asmaa",
    author_email=" zoubida.boudjenane@univ-mascara.dz",
    url="https://github.com/AsmaaBoudjenane/text-mining-etl-spark",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "pyspark",
        "findspark",
        "rarfile",
        "scikit-learn",
        "textblob",
        "wordcloud",
        "plotly",
        "matplotlib",
        "pandas",
        "numpy",
        "nltk",
        "beautifulsoup4",
        "chardet",
        "openpyxl",
    ],
    python_requires=">=3.8",
)
