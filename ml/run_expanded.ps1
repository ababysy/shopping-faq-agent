# 扩充数据训练：模板测试集 + 真实问法测试集双评估
# 用法（项目根目录）： powershell -ExecutionPolicy Bypass -File ml\run_expanded.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Data = "data/processed_expanded"
$Extra = "$Data/real_test.jsonl"

Write-Host "== TF-IDF (expanded) =="
python ml/train_baseline.py --data-dir $Data --extra-test $Extra --name tfidf-expanded --class-weights

Write-Host "== TextCNN (expanded) =="
python ml/train_textcnn.py --data-dir $Data --extra-test $Extra --name textcnn-expanded --class-weights

Write-Host "== rbt3 (expanded) =="
python ml/train_bert.py --model-path model_cache/modelscope/dienstag_rbt3 --data-dir $Data --extra-test $Extra --name rbt3-expanded --epochs 8 --lr 2e-5 --max-len 64 --batch-size 16 --class-weights

Write-Host "== BERT-base (expanded) =="
python ml/train_bert.py --model-path model_cache/modelscope/dienstag_chinese-roberta-wwm-ext --data-dir $Data --extra-test $Extra --name roberta-expanded --epochs 4 --lr 2e-5 --max-len 64 --batch-size 16 --class-weights

Write-Host "== Summary =="
python ml/summarize.py
