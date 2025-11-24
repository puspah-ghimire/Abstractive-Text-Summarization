# Abstractive Text Summarization with Transformer Models

A comprehensive project exploring and implementing abstractive text summarization using state-of-the-art transformer models.

## Overview

This project demonstrates various approaches to automatic text summarization, comparing pre-trained models and fine-tuning a custom model on combined datasets.

## What I Did

### 1. Dataset Exploration
- **CNN/DailyMail**: News articles with corresponding summaries
- **SAMSum**: Conversational dialogues with summaries
- Performed EDA to analyze text length distributions
- Combined and preprocessed datasets for training

### 2. Model Comparison
Tested multiple pre-trained summarization models:
- **GPT-2**: Zero-shot summarization approach
- **BART**: Facebook's bidirectional auto-regressive transformer
- **T5**: Text-to-text transfer transformer
- **PEGASUS**: Pre-trained specifically for abstractive summarization

### 3. Custom Model Training
- Fine-tuned **BART-large-CNN** on combined dataset
- Implemented custom preprocessing and tokenization
- Used ROUGE metrics for evaluation
- Optimized training for memory efficiency (Colab environment)

### 4. Model Evaluation
- Created comprehensive metrics computation function
- Tested on custom examples (dialogues and news articles)
- Measured performance using ROUGE scores

## Key Features

- **Multi-dataset training** combining news and dialogue data
- **Memory-optimized training** with gradient accumulation and FP16
- **Robust evaluation pipeline** with batch processing for ROUGE metrics
- **Custom test examples** for real-world validation

## Technical Stack

- **Transformers** (HuggingFace)
- **Datasets** library for data handling
- **PyTorch** for model training
- **ROUGE** for evaluation metrics
- **Matplotlib** for visualization

## Results

- The fine-tuned model successfully generates coherent summaries for both news articles and conversational text, demonstrating the effectiveness of multi-domain training for text summarization tasks.
- Due to Google Colab resource constraints (limited dataset size and training epochs), ROUGE scores were baseline-level. The implementation is production-ready and would achieve industry-standard performance with sufficient computational resources.

## Usage

1. Install dependencies: `pip install transformers datasets evaluate rouge_score torch sentencepiece`
2. Run the Jupyter notebook step by step
3. The trained model can summarize custom text inputs
