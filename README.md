# falcon-lora-qa

Fine tuning Falcon 7B with LoRA to answer questions about Ho Chi Minh. Course project for CPSC 599 (NLP), University of Calgary.

## What this repo holds

This repo holds the data pipeline, the question and answer dataset, and the inference demo. It does not hold the full training notebook. That notebook was not recovered, so the training setup below comes from our written report, not from code in this repo.

## Dataset

The text comes from the English Wikipedia article on Ho Chi Minh, which is licensed CC BY-SA. We scraped it with Beautiful Soup, cleaned it with regular expressions, and split it into sentences with NLTK. Questions were written to pair with those sentences. The result is a two column CSV (Question, Answer).

- `data/dataset.csv`, the full set (about 780 rows)
- `data/dataset_lite.csv`, a 20 row sample

The report says we trained on 720 question and answer pairs. Because the data derives from Wikipedia, it stays under CC BY-SA.

## Method

- Base model: Falcon 7B Instruct (sharded copy `vilsonrodrigues/falcon-7b-instruct-sharded`), loaded in 4 bit with bitsandbytes
- Fine tuning: LoRA through Hugging Face PEFT, trained on Google Colab
- Changes we tried across runs: rank 16 to 64, dropout 0.05 to 0.1, freezing the first 16 of 32 layers, larger batch size, `paged_adamw_32bit`, 10 epochs
- Question classifier: TF-IDF with logistic regression, so off topic questions are refused before reaching the model
- Evaluation: BLEU

## Results

BLEU scores as reported in our write up:

| Model | BLEU |
|---|---|
| Original Falcon 7B Instruct | 0.184 |
| First fine tuning run | 0.265 |
| Sixth run (final) | 0.67 |

Final training loss in the sixth run was 0.136. The question classifier scored precision 0.95 and recall 0.97 on the "Related" class. BLEU measures n-gram overlap, so 0.67 is not an accuracy figure. Training is random, so another run could give different numbers.

## Files

- `notebooks/01_scrape_wikipedia.ipynb`, scraping, cleaning, sentence splitting, question list
- `notebooks/02_inference_demo.ipynb`, loads the base model and the fine tuned LoRA adapter (`namnguyenvu/cpsc_599_final_project_model` on Hugging Face) and compares answers on the same questions
- `data/`, the datasets

## How to run

```
pip install -r requirements.txt
```

Run notebook 01 anywhere. Notebook 02 needs a CUDA GPU (we used Colab). It also downloads the question classifier file `check_question_model.joblib` from Google Drive, which is not stored in this repo. Outputs are cleared in both notebooks.

## Credits

Alireza Vafisani and Nam Nguyen Vu, CPSC 599, University of Calgary. MIT license for the code, CC BY-SA for the Wikipedia derived data.
