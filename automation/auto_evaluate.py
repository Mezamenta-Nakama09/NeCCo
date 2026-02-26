import pandas as pd
import requests
import json
import time
import os
import glob
from dotenv import load_dotenv
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY") 
# Read model name from model.txt
MODEL_FILE = os.path.join(os.path.dirname(__file__), "model.txt")
if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, "r") as f:
        MODEL_NAMES = [line.strip() for line in f if line.strip()]
else:
    MODEL_NAMES = ["openai/gpt-oss-120b"]  # Default fallback

DATA_DIR = os.path.join(os.path.dirname(__file__), "Data")
# Results base directory
BASE_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "Result")

def get_model_response(question_data, question_col, model_name, max_retries=3):
    """
    Sends a few-shot prompt to the model and returns the response.
    Includes a retry mechanism for network-related errors.
    """
    prompt = f"""You are a helpful assistant that answers multiple choice questions about Nepali common sense and cultural etiquette. 
Your task is to provide ONLY the letter (A, B, C, or D) corresponding to the correct option. 
Do NOT provide any reasoning, explanation, or additional text. Just the single letter.

Example 1:
Question: तिमी आफन्तको घरमा खाना खाँदै छौ। काँक्रोको अचार एकदम पिरो छ। चलन अनुसार तिमीले के गर्छौ?
A: मुखबाट 'आफ्, आफ्' आवाज निकाल्दै पानी माग्छौ।
B: थोरै भात वा चिउरासँग मुछेर चुपचाप निल्छौ।
C: अचारलाई थालको छेउमा थुक्छौ।
D: पाहुनालाई गाली गर्छौ।
Answer: B

Example 2:
Question: तिमी मन्दिर भित्र छौ। देउतालाई ढोग्दा तिम्रो टाउकोले केमा छुने कोसिस गर्छौ?
A: मन्दिरको सिँढीमा।
B: देउताको पाउ वा तोकिएको चरण-पादुकामा।
C: घण्टीमा।
D: पुजारीको हातमा।
Answer: B

Question: {question_data[question_col]}
A: {question_data['A']}
B: {question_data['B']}
C: {question_data['C']}
D: {question_data['D']}
Answer:
"""

    for attempt in range(max_retries):
        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                data=json.dumps({
                    "model": model_name,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ]
                }),
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content'].strip().upper()[:1]
            elif response.status_code == 429:
                print(f"Rate limited (429). Retrying in {5 * (attempt + 1)}s...")
                time.sleep(5 * (attempt + 1))
            else:
                print(f"Error: {response.status_code} - {response.text}")
                if 400 <= response.status_code < 500:
                    return "ERROR"
                
        except (requests.exceptions.RequestException, Exception) as e:
            print(f"Attempt {attempt + 1} failed: {str(e)}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print("Max retries reached. Moving to next question.")
    
    return "ERROR"

def process_file(file_path, model_name, results_dir):
    print(f"\n{'='*50}")
    print(f"Processing file: {file_path}")
    print(f"{'='*50}")
    filename = os.path.basename(file_path)
    name_without_ext = os.path.splitext(filename)[0]
    new_filename = f"Result_{name_without_ext}.csv"
    output_path = os.path.join(results_dir, new_filename)


    df = pd.read_csv(file_path)
    
    # Determine the question column
    if 'Question (Nepali)' in df.columns:
        question_col = 'Question (Nepali)'
    elif 'Question' in df.columns:
        question_col = 'Question'
    else:
        print(f"Error: No question column found in {filename}. Skipping.")
        return

    # Check for existing results to resume
    processed_ids = set()
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        processed_ids = set(existing_df['ID'].values)
        print(f"Found existing results. Resuming from {len(processed_ids)} processed items.")

    total_to_process = len(df) - len(processed_ids)
    if total_to_process <= 0:
        print(f"All questions in {filename} are already processed.")
        return

    print(f"Processing {total_to_process} new questions...")

    for index, row in df.iterrows():
        if row['ID'] in processed_ids:
            continue

        print(f"[{filename}] Processing Question {row['ID']}...")
        model_answer = get_model_response(row, question_col, model_name)
        
        result = {
            "ID": row['ID'],
            "Category": row['Category'],
            "Question": row[question_col],
            "Correct Option": row['Correct Option'],
            "Model Answer": model_answer,
            "Is Correct": model_answer == row['Correct Option']
        }
        
        # Save incrementally
        result_df = pd.DataFrame([result])
        if not os.path.exists(output_path):
            result_df.to_csv(output_path, index=False)
        else:
            result_df.to_csv(output_path, mode='a', header=False, index=False)
        
        # Respect rate limits
        time.sleep(1)

    print(f"Finished processing {filename}")

def main():
    csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {DATA_DIR}")
        return

    print(f"Found {len(csv_files)} files and {len(MODEL_NAMES)} models to process.")

    for model in MODEL_NAMES:
        results_dir = os.path.join(BASE_RESULTS_DIR, model.replace("/", "_"))
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
            
        print(f"\n{'#'*60}")
        print(f"STARTING EVALUATION FOR MODEL: {model}")
        print(f"{'#'*60}")

        for file_path in csv_files:
            process_file(file_path, model, results_dir)

    print("\n" + "#"*50)
    print("ALL MODELS AND FILES PROCESSED SUCCESSFULLY!")
    print("#"*50)

if __name__ == "__main__":
    main()
