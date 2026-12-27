# OCR Benchmark (FYP) - Single Model on Modal

Ek hi vision-language model Modal (cloud GPU) par host hota hai. Local PC sirf images bhejta hai
aur CER / WER / time / cost ke results nikalta hai. Local GPU ya torch ki zaroorat nahi.

## Folder structure
- modal_inference/modal_app.py  -> model server (vLLM). Model/GPU yahin se badalte hain
- benchmarks/run_benchmark.py   -> runner (Modal call + metrics + summary)
- predict.py                    -> image / folder / PDF se text nikal kar .txt save karta hai
- benchmarks/metrics.py         -> CER / WER
- benchmarks/pdf_to_images.py   -> PDF pages ko images banata hai
- datasets/<name>/images/       -> test images
- datasets/<name>/labels/       -> ground truth, same naam .txt (UTF-8)
- results/                      -> per-dataset CSV + summary CSV
- results/legacy_baselines/     -> purane local engines (EasyOCR, RapidOCR, Tesseract) ke results

## Setup (ek baar)
    pip install -r requirements.txt
    modal setup

## Roz ka workflow
    modal run modal_inference/modal_app.py --image-path datasets/sample/images/01_clean_sentence.png   # 1 image test
    modal deploy modal_inference/modal_app.py                                                          # server deploy
    python benchmarks/run_benchmark.py --datasets sample --gpu-price-per-hour <rate>
    python benchmarks/run_benchmark.py --datasets en_printed:en ur_printed:ur    # pehle in folders mein images + labels rakhein

## Sirf OCR (labels ki zaroorat nahi)
    python predict.py scan.pdf --lang ur
    python predict.py my_images_folder --out results/text

## Model badalna
    $env:OCR_MODEL="Qwen/Qwen3-VL-32B-Instruct"; $env:OCR_GPU="A100-80GB"
    modal deploy modal_inference/modal_app.py
Phir benchmark dobara chalayein. Result files model ke naam se alag save hoti hain.

## Nikalne wale metrics
CER, WER (accuracy) | infer_s (model time) | wall_s (network samet) | output tokens/sec |
cold start | failed images (CER/WER mein shamil nahi) | estimated cost per 1000 images (GPU rate dene par)
