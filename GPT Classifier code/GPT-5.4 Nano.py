import pandas as pd
import time
import os

from openai import OpenAI
from dotenv import load_dotenv


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("Test Emails.csv")


# ==========================================
# CREATE EMPTY PREDICTION COLUMN
# ==========================================

if "llm_prediction" not in df.columns:
    df["llm_prediction"] = ""


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "gpt-5.4-nano-2026-03-17"

REQUEST_DELAY = 2

MAX_RETRIES = 5

SAVE_PATH = "results/llm_results_partial.csv"

FINAL_SAVE_PATH = "results/llm_results.csv"


# ==========================================
# LOOP THROUGH EMAILS
# ==========================================

for index, row in df.iterrows():

    # Skip already-processed rows
    if pd.notna(row["llm_prediction"]) and row["llm_prediction"] != "":
        print(f"Skipping email {index + 1} (already processed)")
        continue

    email = row["text_combined"]

    print("\n===================================")
    print(f"Processing email {index + 1}/{len(df)}")
    print("===================================")

    prompt = f"""
You are a phishing email detector.

Classify the following email as either:
- phishing
- legitimate

IMPORTANT:
- Answer with ONLY ONE WORD.
- Do not explain.
- Do not add punctuation.

Email:
{email}
"""

    retry_count = 0

    success = False

    while not success and retry_count < MAX_RETRIES:

        try:

            print("Sending request to OpenAI API...")

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0
            )

            prediction = (
                response
                .choices[0]
                .message
                .content
                .strip()
                .lower()
            )

            # ==========================================
            # NORMALIZE OUTPUT
            # ==========================================

            if "phishing" in prediction:
                prediction = "phishing"
            else:
                prediction = "legitimate"

            print(f"Prediction: {prediction}")

            # ==========================================
            # SAVE PREDICTION
            # ==========================================

            df.loc[index, "llm_prediction"] = prediction

            # ==========================================
            # SAVE PARTIAL RESULTS
            # ==========================================

            df.to_csv(
                SAVE_PATH,
                index=False
            )

            print(f"Partial save completed.")

            success = True

            # ==========================================
            # DELAY BETWEEN REQUESTS
            # ==========================================

            print(f"Waiting {REQUEST_DELAY} seconds...\n")

            time.sleep(REQUEST_DELAY)

        except Exception as e:

            retry_count += 1

            print("\nERROR OCCURRED")
            print(e)

            print(f"Retry {retry_count}/{MAX_RETRIES}")

            wait_time = 10

            print(f"Waiting {wait_time} seconds before retry...\n")

            time.sleep(wait_time)

    # ==========================================
    # IF ALL RETRIES FAIL
    # ==========================================

    if not success:

        print(f"FAILED to process email {index + 1}")

        df.loc[index, "llm_prediction"] = "error"

        df.to_csv(
            SAVE_PATH,
            index=False
        )


# ==========================================
# FINAL SAVE
# ==========================================

df.to_csv(
    FINAL_SAVE_PATH,
    index=False
)

print("\n===================================")
print("CLASSIFICATION FINISHED")
print("===================================")

print(f"Final results saved to:")
print(FINAL_SAVE_PATH)