# Review Search Engine & User Feedback Analysis with Spark  

 A scalable system for **textual information retrieval** and **user review analysis** using **Apache Spark**.  
This project extracts documents, cleans and preprocesses text, builds a search engine with **TF-IDF**, clusters documents, performs **sentiment analysis**, and generates rich **visualizations and reports**.  

---

## Features  
- **ETL Pipeline**  
  - Extracts text from `.rar` archives and CSV review files.  
  - Preprocesses text (tokenization, stopword removal, normalization).  
  - Stores processed data into Excel for easy reuse.  

- **Search Engine (IR)**  
  - TF-IDF vectorization of documents.  
  - Cosine similarity for information retrieval.  
  - Cluster analysis with **K-Means**.  

- **Sentiment Analysis**  
  - Classify user reviews as **Positive, Negative, or Neutral**.  
  - Supports both Spark and TextBlob fallback for reliability.  

- **Visualization & Reports**  
  - Wordclouds of frequent terms.  
  - Distribution of review lengths and sentiment categories.  
  - Interactive **HTML report** + saved figures.  

---

## 📂 Project Structure  
text-mining-spark/
├── src/
│ ├── etl_with_spark.py # ETL: extraction + Spark preprocessing
│ ├── search_system.py # IR: TF-IDF search, clustering, sentiment
│ ├── sentiment.py # Helper for sentiment analysis
│ └── init.py # Marks src as a package
│
├── scripts/
│ └── main_etl_with_spark.py # Entry point: run ETL + analysis
│
├── data/
│ ├── raw/ # Input RAR + CSV files 
│
├── results/
│ ├── figures/ # Generated plots & wordclouds
│ └── outputs/ 
│
├── notebooks/
│ └── Miniprojet.ipynb # Original Colab notebook (archived)
│
├── requirements.txt # Dependencies
├── setup.py # Installable as a package
├── README.md # Project documentation
├── LICENSE # License (MIT by default)
└── .gitignore # Ignore unnecessary files


## ⚙️ Installation  

1. Clone the repo:  
   ```bash
   git clone https://github.com/AsmaaBoudjenane/text-mining-etl-spark.git
   cd <text-mining-etl-spark>

2. python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
3. pip install -r requirements.txt

Run the full pipeline (ETL + Analysis):
python scripts/main_etl_with_spark.py

Or run in Python:
from src.etl_with_spark import ETLProcessorWithSpark
from src.search_system import SearchSystemWithSpark

# ETL
etl = ETLProcessorWithSpark()
documents = etl.extract_from_rar("data/raw/Miniprojet.rar")
reviews = etl.process_reviews_with_spark("data/raw/Searchreview.CSV")
etl.save_to_excel(documents, reviews, "data/processed/processed_data.xlsx")

# Analysis
system = SearchSystemWithSpark("data/processed/processed_data.xlsx")
system.build_search_index()
results = system.search("machine learning")
print(results)

Example Outputs

processed_data.xlsx → Clean dataset of documents + reviews.

analysis_results_spark.png → Cluster distribution, sentiment distribution, wordclouds.

rapport_analyse_spark.html → Full interactive HTML report.

🛠️ Tech Stack

Apache Spark → Distributed text processing.

scikit-learn → TF-IDF & clustering.

TextBlob → Sentiment analysis.

WordCloud, Matplotlib, Plotly → Visualizations.

Pandas & Excel → Data handling & exports.

📄 License

This project is licensed under the MIT License – feel free to use and modify it.

👩‍💻 Author

Developed by Boudjenane Zoubida Asmaa
Master's in Intelligent Systems Engineering/Computer Science
📧 Contact: zoubida.boudjenane@univ-mascara.dz
🔗 GitHub: AsmaaBoudjenane
