# Databricks notebook source
# Create Database
spark.sql("CREATE DATABASE IF NOT EXISTS sentiment_db")
spark.sql("USE sentiment_db")
print("✅ Database 'sentiment_db' created successfully!")

# COMMAND ----------

# Load CSV from Databricks Volume
df = spark.read.format("csv") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load("/Volumes/sentimentdatabricks/default/sentiment_volume/Social Media Sentiment Analysis (2).csv")

print(f"✅ Loaded {df.count()} rows!")
df.show(5)

# COMMAND ----------

# Fix column names and Save as Delta Table
from pyspark.sql import functions as F

# Clean column names - remove special characters
new_columns = [c.strip()
               .replace(" ", "_")
               .replace(",", "")
               .replace(";", "")
               .replace("{", "")
               .replace("}", "")
               .replace("(", "")
               .replace(")", "")
               .replace("\n", "")
               .replace("\t", "")
               .replace("=", "")
               for c in df.columns]

# Rename all columns
df_clean = df.toDF(*new_columns)

print("✅ Cleaned Column Names:")
print(df_clean.columns)

# Save as Delta Table
df_clean.write.format("delta") \
    .mode("overwrite") \
    .saveAsTable("sentiment_db.raw_social_media")

print("✅ Table 'raw_social_media' created!")
spark.sql("SELECT COUNT(*) as Total FROM sentiment_db.raw_social_media").show()

# COMMAND ----------

# Install Azure Library
import subprocess
subprocess.run(["pip", "install", "azure-ai-textanalytics"], capture_output=True)

from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential
import pandas as pd

# Azure Keys
KEY      = "YOUR_API_KEY"
ENDPOINT = "https://sentimentlanguageservice.cognitiveservices.azure.com/"

# Connect to Azure Language Service
client = TextAnalyticsClient(
    endpoint=ENDPOINT,
    credential=AzureKeyCredential(KEY)
)
print("✅ Connected to Azure Language Service!")

# Load data from Delta Table
pdf = spark.sql("SELECT * FROM sentiment_db.raw_social_media").toPandas()
texts = pdf['Text'].astype(str).tolist()

print(f"🔍 Analyzing {len(texts)} posts...\n")

# Analyze Sentiment in batches of 10
results = []
for i in range(0, len(texts), 10):
    batch    = texts[i:i+10]
    response = client.analyze_sentiment(batch)
    for doc in response:
        if not doc.is_error:
            results.append({
                'Azure_Sentiment' : doc.sentiment,
                'Positive_Score'  : round(doc.confidence_scores.positive, 2),
                'Neutral_Score'   : round(doc.confidence_scores.neutral,  2),
                'Negative_Score'  : round(doc.confidence_scores.negative, 2)
            })
        else:
            results.append({
                'Azure_Sentiment' : 'unknown',
                'Positive_Score'  : 0,
                'Neutral_Score'   : 0,
                'Negative_Score'  : 0
            })
    print(f"  ✅ Processed {min(i+10, len(texts))}/{len(texts)} rows...")

print("\n🎉 Sentiment Analysis Complete!")

# COMMAND ----------

# Save Results to Delta Table
results_df = pd.DataFrame(results)
pdf['Azure_Sentiment'] = results_df['Azure_Sentiment']
pdf['Positive_Score']  = results_df['Positive_Score']
pdf['Neutral_Score']   = results_df['Neutral_Score']
pdf['Negative_Score']  = results_df['Negative_Score']

# Convert to Spark DataFrame
final_df = spark.createDataFrame(pdf)

# Save as Delta Table
final_df.write.format("delta") \
    .mode("overwrite") \
    .saveAsTable("sentiment_db.sentiment_results")

print("✅ Results saved to Delta Table!")
print("\n📊 Sentiment Summary:")
spark.sql("""
    SELECT 
        Azure_Sentiment,
        COUNT(*) as Total_Posts,
        ROUND(AVG(Positive_Score) * 100, 2) as Avg_Positive_Pct,
        ROUND(AVG(Negative_Score) * 100, 2) as Avg_Negative_Pct
    FROM sentiment_db.sentiment_results
    GROUP BY Azure_Sentiment
    ORDER BY Total_Posts DESC
""").show()

# COMMAND ----------

# SQL Analysis by Platform and Country
print("📊 Sentiment by Platform:")
spark.sql("""
    SELECT Platform, Azure_Sentiment, COUNT(*) as Total
    FROM sentiment_db.sentiment_results
    GROUP BY Platform, Azure_Sentiment
    ORDER BY Platform, Total DESC
""").show()

print("🌍 Sentiment by Country:")
spark.sql("""
    SELECT Country, Azure_Sentiment, COUNT(*) as Total
    FROM sentiment_db.sentiment_results
    GROUP BY Country, Azure_Sentiment
    ORDER BY Total DESC
""").show(20)

print("📅 Sentiment by Month:")
spark.sql("""
    SELECT Month, Azure_Sentiment, COUNT(*) as Total
    FROM sentiment_db.sentiment_results
    GROUP BY Month, Azure_Sentiment
    ORDER BY Month
""").show()

# COMMAND ----------

# Get Databricks Connection Details for Power BI
spark_context = spark.sparkContext
print("="*60)
print("🔗 POWER BI CONNECTION DETAILS")
print("="*60)
print(f"✅ Database    : sentiment_db")
print(f"✅ Table 1     : sentiment_db.raw_social_media")
print(f"✅ Table 2     : sentiment_db.sentiment_results")
print("="*60)

# Show final data sample
print("\n📊 Final Results Sample:")
spark.sql("""
    SELECT 
        Text,
        Sentiment,
        Azure_Sentiment,
        Positive_Score,
        Negative_Score,
        Platform,
        Country,
        Month
    FROM sentiment_db.sentiment_results
    LIMIT 10
""").show(truncate=30)

print("\n✅ PROJECT COMPLETE!")
print("✅ Now connect Power BI to Databricks!")

# COMMAND ----------

