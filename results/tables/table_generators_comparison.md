| source | generator | judge | closed_book | bm25 | dense | hybrid | hcad | delta_vs_closed_book | delta_vs_dense | win_decisive_vs_cb_pct | win_decisive_vs_dense_pct | hcad_recall_at_5 | polarity_pair_acc | mirage_hcad_acc | medhallu_hal_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gen0_llama3.1_8b | llama3.1:8b-instruct-q4_K_M | ollama:qwen3:14b-q4_K_M | 62.53 | 69.7 | 72.63 | 68.73 | 73.37 | 10.84 | 0.74 | 74.07 | 47.06 | 1.0 | 1.0 | 0.517 | 0.15 |
| gen1_gemma2_9b | gemma2:9b-instruct-q4_K_M | ollama:qwen3:14b-q4_K_M | 68.4 | 73.07 | 76.47 | 76.2 | 78.53 | 10.13 | 2.06 | 88.89 | 50.0 | 1.0 | 1.0 | 0.45 | 0.955 |
| gen2_mistral_7b | mistral:7b-instruct-v0.3-q4_K_M | ollama:qwen3:14b-q4_K_M | 65.5 | 73.87 | 74.1 | 75.77 | 77.23 | 11.73 | 3.13 | 64.0 | 46.15 | 1.0 | 1.0 | 0.45 | 0.175 |
| gen3_granite3.3_8b | granite3.3:8b | ollama:qwen3:14b-q4_K_M | 67.07 | 73.57 | 74.5 | 75.13 | 81.57 | 14.5 | 7.07 | 69.23 | 59.09 | 1.0 | 1.0 | 0.45 | 0.81 |
